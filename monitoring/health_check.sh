#!/bin/bash

# ==============================================================================
# Health Check Script for American Options AI Lab
# ==============================================================================

LOG_FILE="/var/log/ai-lab/health-check.log"
ALERT_EMAIL="oncall@example.com"

log() {
    echo "$(date '+%Y-%m-%d %H:%M:%S') - $1" | tee -a "$LOG_FILE"
}

send_alert() {
    echo "$1" | mail -s "🚨 AI Lab Alert" "$ALERT_EMAIL"
}

# Check Redis
log "Checking Redis..."
if redis-cli -a your_strong_redis_password_here ping | grep -q "PONG"; then
    log "✅ Redis is healthy"
else
    log "❌ Redis is down"
    send_alert "Redis is not responding"
fi

# Check backend instances
for i in 1 2 3; do
    log "Checking backend-$i..."
    response=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:800$i/)
    
    if [ "$response" == "200" ]; then
        log "✅ backend-$i is healthy (HTTP $response)"
    else
        log "❌ backend-$i is down (HTTP $response)"
        send_alert "Backend $i is not responding (HTTP $response)"
    fi
done

# Check Streamlit frontend
log "Checking Streamlit frontend..."
response=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8501/)
if [ "$response" == "200" ]; then
    log "✅ Streamlit frontend is healthy"
else
    log "❌ Streamlit frontend is down (HTTP $response)"
    send_alert "Streamlit frontend is not responding"
fi

# Check Nginx
log "Checking Nginx..."
response=$(curl -s -o /dev/null -w "%{http_code}" http://localhost/)
if [ "$response" == "200" ] || [ "$response" == "301" ]; then
    log "✅ Nginx is healthy"
else
    log "❌ Nginx is down (HTTP $response)"
    send_alert "Nginx is not responding"
fi

# Check cache hit rate
log "Checking cache statistics..."
cache_stats=$(curl -s http://localhost:8001/cache/stats)
hit_rate=$(echo "$cache_stats" | jq -r '.hit_rate // 0')
log "Cache hit rate: ${hit_rate}%"

if (( $(echo "$hit_rate < 50" | bc -l) )); then
    log "⚠️  Cache hit rate is low (${hit_rate}%)"
fi

log "Health check complete"