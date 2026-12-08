import { useEffect, useRef, useState, useCallback } from 'react'

export interface WSEvent {
  event_type: 'taken_item' | 'low_stock' | 'planogram_violation' | 'customer_exit'
  timestamp: string
  data: Record<string, unknown>
}

interface UseWebSocketReturn {
  events: WSEvent[]
  isConnected: boolean
  clearEvents: () => void
}

/**
 * Custom hook for real-time WebSocket event streaming.
 * Auto-reconnects with exponential backoff on disconnect.
 */
export function useWebSocket(maxEvents = 100): UseWebSocketReturn {
  const [events, setEvents] = useState<WSEvent[]>([])
  const [isConnected, setIsConnected] = useState(false)
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectTimeout = useRef<number | null>(null)
  const retryCount = useRef(0)

  const connect = useCallback(() => {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const host = window.location.host
    const wsUrl = `${protocol}//${host}/ws/events`

    try {
      const ws = new WebSocket(wsUrl)
      wsRef.current = ws

      ws.onopen = () => {
        setIsConnected(true)
        retryCount.current = 0
        console.log('[WS] Connected to event stream')
      }

      ws.onmessage = (event) => {
        try {
          const parsed: WSEvent = JSON.parse(event.data)
          setEvents((prev) => [parsed, ...prev].slice(0, maxEvents))
        } catch {
          console.warn('[WS] Invalid message:', event.data)
        }
      }

      ws.onclose = () => {
        setIsConnected(false)
        console.log('[WS] Disconnected')
        // Exponential backoff: 1s, 2s, 4s, 8s, max 30s
        const delay = Math.min(1000 * Math.pow(2, retryCount.current), 30000)
        retryCount.current += 1
        reconnectTimeout.current = window.setTimeout(connect, delay)
      }

      ws.onerror = () => {
        ws.close()
      }
    } catch {
      console.warn('[WS] Connection failed, retrying...')
      const delay = Math.min(1000 * Math.pow(2, retryCount.current), 30000)
      retryCount.current += 1
      reconnectTimeout.current = window.setTimeout(connect, delay)
    }
  }, [maxEvents])

  useEffect(() => {
    connect()
    return () => {
      wsRef.current?.close()
      if (reconnectTimeout.current) clearTimeout(reconnectTimeout.current)
    }
  }, [connect])

  const clearEvents = useCallback(() => setEvents([]), [])

  return { events, isConnected, clearEvents }
}
