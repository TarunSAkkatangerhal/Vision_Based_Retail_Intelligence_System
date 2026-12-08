###############################################################################
# Dashboard Dockerfile — Multi-stage build
#
# Stage 1 (build): Builds the React frontend with Node 20
# Stage 2 (serve): Serves the static build via nginx:alpine
#
# Build context: dashboard/
# Usage:  docker build -t retail-dashboard ./dashboard
###############################################################################

# ─── Stage 1: Build the React frontend ───────────────────────────────────────
FROM node:20-alpine AS build

WORKDIR /app

# Copy package manifests first for layer caching
COPY frontend/package.json frontend/package-lock.json* ./

# Install dependencies (npm ci for reproducible builds if lock file exists)
RUN if [ -f package-lock.json ]; then \
        npm ci --no-audit --no-fund; \
    else \
        npm install --no-audit --no-fund; \
    fi

# Copy the rest of the frontend source
COPY frontend/ ./

# Build the production bundle
RUN npm run build

# ─── Stage 2: Serve with Nginx ───────────────────────────────────────────────
FROM nginx:alpine AS runtime

LABEL maintainer="Retail Intelligence Team"
LABEL description="Nginx reverse proxy + React SPA for Retail Dashboard"

# Remove default nginx site config
RUN rm -rf /etc/nginx/conf.d/default.conf /usr/share/nginx/html/*

# Copy custom nginx configuration
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Copy built React assets from the build stage
COPY --from=build /app/dist /usr/share/nginx/html

# Install curl for health checks (not in alpine by default)
RUN apk add --no-cache curl

# Non-root nginx (optional hardening — nginx master still runs as root for port 80)
EXPOSE 80

# Health check
HEALTHCHECK --interval=15s --timeout=10s --start-period=15s --retries=5 \
    CMD curl -f http://localhost:80/ || exit 1

CMD ["nginx", "-g", "daemon off;"]
