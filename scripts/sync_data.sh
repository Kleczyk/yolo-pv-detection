#!/bin/bash
# ============================================
# Skrypt do synchronizacji danych przez SSH
# ============================================
#
# Użycie:
#   ./scripts/sync_data.sh upload   # wyślij dane na serwer
#   ./scripts/sync_data.sh download # pobierz dane z serwera
#
# Konfiguracja:
#   Ustaw zmienne SERVER, USER, REMOTE_PATH poniżej
#   lub przez zmienne środowiskowe:
#   export PV_SERVER="user@server.com"
#   export PV_REMOTE_PATH="/path/to/data"

set -e

# ============================================
# KONFIGURACJA - DOSTOSUJ DO SWOJEGO SERWERA
# ============================================
SERVER="${PV_SERVER:-user@your-server.com}"
REMOTE_PATH="${PV_REMOTE_PATH:-/home/user/pv_detection_data}"

# Lokalne ścieżki (względem katalogu projektu)
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOCAL_CONTAMINATION="$PROJECT_DIR/dataset_contamination"
LOCAL_DEFECTS="$PROJECT_DIR/dataset_defects"
LOCAL_RUNS="$PROJECT_DIR/runs"

# ============================================
# FUNKCJE
# ============================================

show_help() {
    echo "Synchronizacja danych YOLO PV Detection"
    echo ""
    echo "Użycie: $0 [upload|download|status]"
    echo ""
    echo "Komendy:"
    echo "  upload    - Wyślij dane na serwer"
    echo "  download  - Pobierz dane z serwera"
    echo "  status    - Sprawdź co jest na serwerze"
    echo ""
    echo "Konfiguracja (zmienne środowiskowe):"
    echo "  PV_SERVER      - adres serwera (np. user@server.com)"
    echo "  PV_REMOTE_PATH - ścieżka na serwerze"
    echo ""
    echo "Aktualna konfiguracja:"
    echo "  SERVER: $SERVER"
    echo "  REMOTE_PATH: $REMOTE_PATH"
}

upload_data() {
    echo "============================================"
    echo "📤 Wysyłanie danych na serwer..."
    echo "============================================"
    echo "Serwer: $SERVER"
    echo "Ścieżka: $REMOTE_PATH"
    echo ""
    
    # Utwórz folder na serwerze
    ssh "$SERVER" "mkdir -p $REMOTE_PATH"
    
    # Wyślij dataset_contamination
    if [ -d "$LOCAL_CONTAMINATION" ]; then
        echo "📁 Wysyłanie dataset_contamination..."
        rsync -avz --progress "$LOCAL_CONTAMINATION/" "$SERVER:$REMOTE_PATH/dataset_contamination/"
    fi
    
    # Wyślij dataset_defects
    if [ -d "$LOCAL_DEFECTS" ]; then
        echo "📁 Wysyłanie dataset_defects..."
        rsync -avz --progress "$LOCAL_DEFECTS/" "$SERVER:$REMOTE_PATH/dataset_defects/"
    fi
    
    # Wyślij wytrenowane modele (opcjonalnie)
    if [ -d "$LOCAL_RUNS" ]; then
        echo "📁 Wysyłanie runs/ (modele)..."
        rsync -avz --progress "$LOCAL_RUNS/" "$SERVER:$REMOTE_PATH/runs/"
    fi
    
    echo ""
    echo "✅ Upload zakończony!"
}

download_data() {
    echo "============================================"
    echo "📥 Pobieranie danych z serwera..."
    echo "============================================"
    echo "Serwer: $SERVER"
    echo "Ścieżka: $REMOTE_PATH"
    echo ""
    
    # Pobierz dataset_contamination
    echo "📁 Pobieranie dataset_contamination..."
    mkdir -p "$LOCAL_CONTAMINATION"
    rsync -avz --progress "$SERVER:$REMOTE_PATH/dataset_contamination/" "$LOCAL_CONTAMINATION/"
    
    # Pobierz dataset_defects
    echo "📁 Pobieranie dataset_defects..."
    mkdir -p "$LOCAL_DEFECTS"
    rsync -avz --progress "$SERVER:$REMOTE_PATH/dataset_defects/" "$LOCAL_DEFECTS/"
    
    # Pobierz modele (opcjonalnie)
    echo "📁 Pobieranie runs/ (modele)..."
    mkdir -p "$LOCAL_RUNS"
    rsync -avz --progress "$SERVER:$REMOTE_PATH/runs/" "$LOCAL_RUNS/" 2>/dev/null || true
    
    echo ""
    echo "✅ Download zakończony!"
}

show_status() {
    echo "============================================"
    echo "📊 Status danych na serwerze"
    echo "============================================"
    echo "Serwer: $SERVER"
    echo "Ścieżka: $REMOTE_PATH"
    echo ""
    
    ssh "$SERVER" "
        echo '📁 dataset_contamination:'
        if [ -d '$REMOTE_PATH/dataset_contamination' ]; then
            find '$REMOTE_PATH/dataset_contamination' -type f | wc -l | xargs echo '   Plików:'
            du -sh '$REMOTE_PATH/dataset_contamination' 2>/dev/null | cut -f1 | xargs echo '   Rozmiar:'
        else
            echo '   (brak)'
        fi
        
        echo ''
        echo '📁 dataset_defects:'
        if [ -d '$REMOTE_PATH/dataset_defects' ]; then
            find '$REMOTE_PATH/dataset_defects' -type f | wc -l | xargs echo '   Plików:'
            du -sh '$REMOTE_PATH/dataset_defects' 2>/dev/null | cut -f1 | xargs echo '   Rozmiar:'
        else
            echo '   (brak)'
        fi
        
        echo ''
        echo '📁 runs/ (modele):'
        if [ -d '$REMOTE_PATH/runs' ]; then
            find '$REMOTE_PATH/runs' -name '*.pt' | wc -l | xargs echo '   Modeli .pt:'
            du -sh '$REMOTE_PATH/runs' 2>/dev/null | cut -f1 | xargs echo '   Rozmiar:'
        else
            echo '   (brak)'
        fi
    "
}

# ============================================
# GŁÓWNA LOGIKA
# ============================================

case "${1:-}" in
    upload)
        upload_data
        ;;
    download)
        download_data
        ;;
    status)
        show_status
        ;;
    *)
        show_help
        ;;
esac

