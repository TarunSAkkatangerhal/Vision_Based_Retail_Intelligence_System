import { useState, useEffect, useCallback } from 'react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  PieChart, Pie, Cell, LineChart, Line, ResponsiveContainer, Area, AreaChart,
} from 'recharts'
import { useWebSocket, WSEvent } from './hooks/useWebSocket'

/* ═══════════════════════════════════════════════
   API helpers
   ═══════════════════════════════════════════════ */

const API = '/api'

async function fetchJSON<T>(path: string): Promise<T | null> {
  try {
    const res = await fetch(`${API}${path}`)
    if (!res.ok) return null
    return await res.json() as T
  } catch {
    return null
  }
}

async function postJSON<T>(path: string, body?: unknown): Promise<T | null> {
  try {
    const res = await fetch(`${API}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: body ? JSON.stringify(body) : undefined,
    })
    if (!res.ok) return null
    return await res.json() as T
  } catch {
    return null
  }
}

/* ═══════════════════════════════════════════════
   Types
   ═══════════════════════════════════════════════ */

interface HealthStatus {
  status: string
  db_connected: boolean
  ws_clients: number
}

interface InventoryLog {
  shelf_id: string
  product_name: string
  count: number
  status: string
  timestamp: string
}

interface CustomerLog {
  customer_id: string
  shelf_id: string
  dwell_time_seconds: number
  interaction: string
  emotion?: string
  attention_direction?: string
  timestamp: string
}

interface Promotion {
  shelf_id: string
  reason: string
  confidence_score: number
  suggested_action: string
}

interface PromotionResponse {
  promotions: Promotion[]
}

interface AlertItem {
  id: number
  timestamp: string
  rule_metric: string
  shelf_id?: string
  value: number
  message: string
  acknowledged: boolean
}

interface PlanogramLog {
  shelf_id: string
  compliance_score: number
  violations: string
  timestamp: string
}

/* ═══════════════════════════════════════════════
   Color palettes
   ═══════════════════════════════════════════════ */

const CHART_COLORS = ['#6366f1', '#10b981', '#f59e0b', '#ef4444', '#3b82f6', '#8b5cf6', '#ec4899']
const PIE_COLORS = ['#10b981', '#f59e0b', '#ef4444', '#3b82f6']

/* ═══════════════════════════════════════════════
   App Component
   ═══════════════════════════════════════════════ */

export default function App() {
  const { events, isConnected } = useWebSocket(50)

  const [health, setHealth] = useState<HealthStatus | null>(null)
  const [inventoryLogs, setInventoryLogs] = useState<InventoryLog[]>([])
  const [customerLogs, setCustomerLogs] = useState<CustomerLog[]>([])
  const [promotions, setPromotions] = useState<Promotion[]>([])
  const [alerts, setAlerts] = useState<AlertItem[]>([])
  const [planogramLogs, setPlanogramLogs] = useState<PlanogramLog[]>([])
  const [loading, setLoading] = useState(true)

  // ── Fetch all data ──
  const refresh = useCallback(async () => {
    const [h, inv, cust, promo, al, plano] = await Promise.all([
      fetchJSON<HealthStatus>('/health'),
      fetchJSON<InventoryLog[]>('/inventory/logs'),
      fetchJSON<CustomerLog[]>('/customers/logs'),
      fetchJSON<PromotionResponse>('/promotions'),
      fetchJSON<AlertItem[]>('/alerts'),
      fetchJSON<PlanogramLog[]>('/planogram/logs'),
    ])
    setHealth(h)
    setInventoryLogs(inv || [])
    setCustomerLogs(cust || [])
    setPromotions(promo?.promotions || [])
    setAlerts(al || [])
    setPlanogramLogs(plano || [])
    setLoading(false)
  }, [])

  useEffect(() => {
    refresh()
    const interval = setInterval(refresh, 15000) // 15s poll
    return () => clearInterval(interval)
  }, [refresh])

  // Refresh on WS events
  useEffect(() => {
    if (events.length > 0) refresh()
  }, [events.length, refresh])

  // ── Computed metrics ──
  const totalProducts = inventoryLogs.length
  const lowStockCount = inventoryLogs.filter(i => i.status === 'low_stock' || i.status === 'empty').length
  const totalCustomers = new Set(customerLogs.map(c => c.customer_id)).size
  const avgDwell = customerLogs.length > 0
    ? (customerLogs.reduce((s, c) => s + c.dwell_time_seconds, 0) / customerLogs.length).toFixed(1)
    : '0'
  const pickedCount = customerLogs.filter(c => c.interaction === 'picked_product').length
  const conversionRate = customerLogs.length > 0
    ? ((pickedCount / customerLogs.length) * 100).toFixed(1)
    : '0'
  const activeAlerts = alerts.filter(a => !a.acknowledged).length

  // ── Chart data ──
  const shelfStockData = Object.entries(
    inventoryLogs.reduce<Record<string, { normal: number; low: number; empty: number }>>((acc, log) => {
      if (!acc[log.shelf_id]) acc[log.shelf_id] = { normal: 0, low: 0, empty: 0 }
      if (log.status === 'normal') acc[log.shelf_id].normal += log.count
      else if (log.status === 'low_stock') acc[log.shelf_id].low += log.count
      else acc[log.shelf_id].empty += 1
      return acc
    }, {})
  ).map(([shelf, d]) => ({ shelf, ...d }))

  const interactionData = (() => {
    const counts: Record<string, number> = {}
    customerLogs.forEach(c => {
      const label = c.interaction === 'picked_product' ? 'Bought'
        : c.interaction === 'replaced_product' ? 'Put Back'
        : c.interaction === 'interested_no_buy' ? 'Interested'
        : 'Passed By'
      counts[label] = (counts[label] || 0) + 1
    })
    return Object.entries(counts).map(([name, value]) => ({ name, value }))
  })()

  const dwellByShelf = Object.entries(
    customerLogs.reduce<Record<string, number[]>>((acc, c) => {
      if (!acc[c.shelf_id]) acc[c.shelf_id] = []
      acc[c.shelf_id].push(c.dwell_time_seconds)
      return acc
    }, {})
  ).map(([shelf, times]) => ({
    shelf,
    avgDwell: +(times.reduce((a, b) => a + b, 0) / times.length).toFixed(1),
    maxDwell: Math.max(...times),
  }))

  // Acknowledge an alert
  const handleAcknowledge = async (id: number) => {
    await postJSON(`/alerts/acknowledge/${id}`)
    refresh()
  }

  if (loading) {
    return (
      <div className="app-container">
        <div className="loading-spinner"><div className="spinner" /></div>
      </div>
    )
  }

  return (
    <div className="app-container">
      {/* ── Header ── */}
      <header className="header">
        <h1>🛒 Retail Intelligence Dashboard</h1>
        <div className="header-status">
          <div className={`status-dot ${isConnected ? 'online' : 'offline'}`} />
          <span style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>
            {isConnected ? 'Live' : 'Offline'}
          </span>
          {health && (
            <span style={{ color: 'var(--text-muted)', fontSize: '0.75rem', fontFamily: 'var(--font-mono)' }}>
              DB: {health.db_connected ? '✓' : '✗'} · WS: {health.ws_clients}
            </span>
          )}
        </div>
      </header>

      {/* ── KPI Cards ── */}
      <div className="kpi-grid">
        <KPICard label="Total Products" value={totalProducts} variant="primary" />
        <KPICard label="Low Stock Items" value={lowStockCount} variant="danger" />
        <KPICard label="Unique Customers" value={totalCustomers} variant="info" />
        <KPICard label="Avg Dwell Time" value={`${avgDwell}s`} variant="warning" />
        <KPICard label="Conversion Rate" value={`${conversionRate}%`} variant="success" />
        <KPICard label="Active Alerts" value={activeAlerts} variant="purple" />
      </div>

      {/* ── Row 1: Stock + Interactions ── */}
      <div className="dashboard-grid">
        <div className="card">
          <div className="card-title"><span className="icon">📦</span> Shelf Stock Levels</div>
          <div className="chart-container">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={shelfStockData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                <XAxis dataKey="shelf" stroke="#64748b" fontSize={12} />
                <YAxis stroke="#64748b" fontSize={12} />
                <Tooltip
                  contentStyle={{ background: '#1a1f35', border: '1px solid rgba(148,163,184,0.12)', borderRadius: 8 }}
                  labelStyle={{ color: '#f1f5f9' }}
                />
                <Legend />
                <Bar dataKey="normal" fill="#10b981" radius={[4, 4, 0, 0]} name="Normal" />
                <Bar dataKey="low" fill="#f59e0b" radius={[4, 4, 0, 0]} name="Low Stock" />
                <Bar dataKey="empty" fill="#ef4444" radius={[4, 4, 0, 0]} name="Empty" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-title"><span className="icon">🛍️</span> Customer Interactions</div>
          <div className="chart-container">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={interactionData}
                  cx="50%"
                  cy="50%"
                  innerRadius={60}
                  outerRadius={100}
                  paddingAngle={4}
                  dataKey="value"
                  label={({ name, percent }) => `${name} ${(percent * 100).toFixed(0)}%`}
                >
                  {interactionData.map((_, i) => (
                    <Cell key={i} fill={PIE_COLORS[i % PIE_COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{ background: '#1a1f35', border: '1px solid rgba(148,163,184,0.12)', borderRadius: 8 }}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* ── Row 2: Dwell Heatmap + Live Events ── */}
      <div className="dashboard-grid">
        <div className="card">
          <div className="card-title"><span className="icon">⏱️</span> Dwell Time by Shelf</div>
          <div className="chart-container">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={dwellByShelf}>
                <defs>
                  <linearGradient id="dwellGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#6366f1" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#6366f1" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                <XAxis dataKey="shelf" stroke="#64748b" fontSize={12} />
                <YAxis stroke="#64748b" fontSize={12} />
                <Tooltip
                  contentStyle={{ background: '#1a1f35', border: '1px solid rgba(148,163,184,0.12)', borderRadius: 8 }}
                  labelStyle={{ color: '#f1f5f9' }}
                />
                <Area type="monotone" dataKey="avgDwell" stroke="#6366f1" fill="url(#dwellGrad)" name="Avg Dwell (s)" />
                <Line type="monotone" dataKey="maxDwell" stroke="#ef4444" strokeDasharray="5 5" name="Max Dwell (s)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-title"><span className="icon">⚡</span> Live Event Feed</div>
          <EventFeed events={events} />
        </div>
      </div>

      {/* ── Row 3: Planogram + Promotions ── */}
      <div className="dashboard-grid">
        <div className="card">
          <div className="card-title"><span className="icon">📐</span> Planogram Compliance</div>
          <PlanogramGrid logs={planogramLogs} />
        </div>

        <div className="card">
          <div className="card-title"><span className="icon">🎯</span> Promotion Suggestions</div>
          <PromotionPanel promotions={promotions} />
        </div>
      </div>

      {/* ── Row 4: Alerts + Recent Customers ── */}
      <div className="dashboard-grid">
        <div className="card">
          <div className="card-title"><span className="icon">🔔</span> Alerts ({activeAlerts})</div>
          <AlertsPanel alerts={alerts} onAcknowledge={handleAcknowledge} />
        </div>

        <div className="card">
          <div className="card-title"><span className="icon">🧍</span> Recent Customer Activity</div>
          <CustomerTimeline logs={customerLogs.slice(0, 20)} />
        </div>
      </div>

      {/* ── Footer ── */}
      <footer style={{ textAlign: 'center', padding: 'var(--space-xl) 0', color: 'var(--text-muted)', fontSize: '0.75rem' }}>
        Vision-Based Retail Intelligence System · Dashboard v2.0
      </footer>
    </div>
  )
}

/* ═══════════════════════════════════════════════
   Sub-Components
   ═══════════════════════════════════════════════ */

function KPICard({ label, value, variant }: { label: string; value: string | number; variant: string }) {
  return (
    <div className={`kpi-card ${variant}`}>
      <div className="kpi-value">{value}</div>
      <div className="kpi-label">{label}</div>
    </div>
  )
}

function EventFeed({ events }: { events: WSEvent[] }) {
  if (events.length === 0) {
    return <div className="empty-state">No live events yet. Waiting for data...</div>
  }
  return (
    <div className="event-feed">
      {events.map((e, i) => (
        <div className="event-item" key={i}>
          <div className={`event-type-dot ${e.event_type}`} />
          <div className="event-content">
            <p>{formatEvent(e)}</p>
            <div className="event-time">{new Date(e.timestamp).toLocaleTimeString()}</div>
          </div>
        </div>
      ))}
    </div>
  )
}

function formatEvent(e: WSEvent): string {
  const d = e.data as Record<string, unknown>
  switch (e.event_type) {
    case 'taken_item':
      return `📦 Item taken from ${d.shelf_id || 'shelf'}: ${d.product_name || 'unknown product'}`
    case 'low_stock':
      return `⚠️ Low stock on ${d.shelf_id}: ${d.product_name || ''} (${d.count} remaining)`
    case 'planogram_violation':
      return `📐 Planogram violation on ${d.shelf_id} — ${d.violation_count} issue(s), score: ${((d.compliance_score as number) * 100).toFixed(0)}%`
    case 'customer_exit':
      return `🚪 Customer ${d.customer_id} left ${d.shelf_id} after ${d.dwell_time_seconds}s (${d.interaction})`
    default:
      return JSON.stringify(d)
  }
}

function PlanogramGrid({ logs }: { logs: PlanogramLog[] }) {
  if (logs.length === 0) {
    return <div className="empty-state">No planogram checks performed yet.</div>
  }

  // Group by shelf, show latest
  const byShelf: Record<string, PlanogramLog> = {}
  logs.forEach(l => { byShelf[l.shelf_id] = l })

  return (
    <div>
      {Object.values(byShelf).map(log => {
        const score = log.compliance_score
        const level = score >= 0.8 ? 'high' : score >= 0.5 ? 'medium' : 'low'
        return (
          <div key={log.shelf_id} style={{ marginBottom: 'var(--space-md)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem' }}>
              <span style={{ color: 'var(--text-primary)', fontWeight: 600 }}>{log.shelf_id}</span>
              <span style={{ color: 'var(--text-secondary)' }}>{(score * 100).toFixed(0)}%</span>
            </div>
            <div className="compliance-bar">
              <div className={`compliance-bar-fill ${level}`} style={{ width: `${score * 100}%` }} />
            </div>
          </div>
        )
      })}
    </div>
  )
}

function PromotionPanel({ promotions }: { promotions: Promotion[] }) {
  if (promotions.length === 0) {
    return <div className="empty-state">No promotion suggestions yet.</div>
  }
  return (
    <div style={{ maxHeight: 350, overflowY: 'auto' }}>
      {promotions.map((p, i) => (
        <div key={i} style={{
          padding: 'var(--space-md)',
          borderBottom: '1px solid var(--border-color)',
        }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
            <span style={{ fontWeight: 600, fontSize: '0.85rem' }}>{p.shelf_id}</span>
            <span className={`badge ${p.confidence_score > 0.7 ? 'low_stock' : 'normal'}`}>
              {(p.confidence_score * 100).toFixed(0)}% conf
            </span>
          </div>
          <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
            {p.suggested_action}
          </p>
          <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: 4, fontFamily: 'var(--font-mono)' }}>
            {p.reason.replace(/_/g, ' ')}
          </div>
        </div>
      ))}
    </div>
  )
}

function AlertsPanel({ alerts, onAcknowledge }: { alerts: AlertItem[]; onAcknowledge: (id: number) => void }) {
  if (alerts.length === 0) {
    return <div className="empty-state">No alerts.</div>
  }
  return (
    <div style={{ maxHeight: 350, overflowY: 'auto' }}>
      {alerts.map(a => (
        <div key={a.id} className={`alert-item ${a.acknowledged ? 'acknowledged' : ''}`}>
          <div style={{ flex: 1 }}>
            <div style={{ fontSize: '0.85rem', fontWeight: 500 }}>{a.message}</div>
            <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginTop: 2 }}>
              {a.rule_metric} · {a.shelf_id || 'all'} · {new Date(a.timestamp).toLocaleTimeString()}
            </div>
          </div>
          {!a.acknowledged && (
            <button onClick={() => onAcknowledge(a.id)}>Acknowledge</button>
          )}
        </div>
      ))}
    </div>
  )
}

function CustomerTimeline({ logs }: { logs: CustomerLog[] }) {
  if (logs.length === 0) {
    return <div className="empty-state">No customer data yet.</div>
  }

  const interactionBadge = (interaction: string) => {
    if (interaction === 'picked_product') return 'picked'
    if (interaction === 'replaced_product') return 'replaced'
    if (interaction === 'interested_no_buy') return 'interested'
    return 'normal'
  }

  const interactionLabel = (interaction: string) => {
    if (interaction === 'picked_product') return '✅ Bought'
    if (interaction === 'replaced_product') return '🔄 Put Back'
    if (interaction === 'interested_no_buy') return '👀 Interested'
    return '🚶 Passed'
  }

  return (
    <table className="data-table">
      <thead>
        <tr>
          <th>Customer</th>
          <th>Shelf</th>
          <th>Dwell</th>
          <th>Action</th>
          <th>Emotion</th>
        </tr>
      </thead>
      <tbody>
        {logs.map((c, i) => (
          <tr key={i}>
            <td style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8rem' }}>{c.customer_id}</td>
            <td>{c.shelf_id}</td>
            <td>{c.dwell_time_seconds}s</td>
            <td><span className={`badge ${interactionBadge(c.interaction)}`}>{interactionLabel(c.interaction)}</span></td>
            <td style={{ fontSize: '0.8rem' }}>
              {c.emotion ? `${c.emotion === 'happy' ? '😊' : c.emotion === 'confused' ? '🤔' : c.emotion === 'frustrated' ? '😤' : '😐'} ${c.emotion}` : '—'}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}
