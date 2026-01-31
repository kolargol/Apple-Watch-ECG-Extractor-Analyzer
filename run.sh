#!/bin/bash
# Run ECG Analyzer in Docker

set -e

ACTION=${1:-help}

case "$ACTION" in
    build)
        echo "Building Docker images..."
        docker build -t ecg-analyzer .
        docker build -t ecg-analyzer-tests -f Dockerfile.test .
        echo "Build complete!"
        ;;
    
    start)
        echo "Starting ECG Analyzer..."
        docker run -d --name ecg-webapp -p 8000:8000 ecg-analyzer
        echo "ECG Analyzer running at http://localhost:8000"
        ;;
    
    stop)
        echo "Stopping ECG Analyzer..."
        docker stop ecg-webapp 2>/dev/null || true
        docker rm ecg-webapp 2>/dev/null || true
        echo "Stopped."
        ;;
    
    restart)
        $0 stop
        $0 start
        ;;
    
    test)
        echo "Running tests in Docker..."
        docker run --rm -v "$(pwd)/ecg.pdf:/app/ecg.pdf:ro" ecg-analyzer-tests
        ;;
    
    logs)
        docker logs -f ecg-webapp
        ;;
    
    compose-up)
        docker-compose up -d
        echo "ECG Analyzer running at http://localhost:8000"
        ;;
    
    compose-down)
        docker-compose down
        ;;
    
    compose-test)
        docker-compose --profile test up --build --abort-on-container-exit tests
        ;;
    
    help|*)
        echo "ECG Analyzer Docker Runner"
        echo ""
        echo "Usage: $0 <command>"
        echo ""
        echo "Commands:"
        echo "  build         Build Docker images"
        echo "  start         Start the web application"
        echo "  stop          Stop the web application"
        echo "  restart       Restart the web application"
        echo "  test          Run tests in Docker"
        echo "  logs          View application logs"
        echo "  compose-up    Start with docker-compose"
        echo "  compose-down  Stop docker-compose"
        echo "  compose-test  Run tests with docker-compose"
        echo "  help          Show this help message"
        ;;
esac
