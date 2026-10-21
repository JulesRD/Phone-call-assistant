# Phone Call Assistant

Ce projet implémente un assistant téléphonique en temps réel, intégrant la reconnaissance vocale (ASR), un modèle de langage (LLM) et la synthèse vocale (TTS). Il dispose d'un backend FastAPI pour l'orchestration, le stockage des données et une interface de supervision.

> **En bref** — Assistant vocal temps réel **100 % local** : la voix de l'appelant est transcrite, comprise par un LLM et la réponse est lue à voix haute, sans aucune API cloud pour l'IA.
>
> - **ASR** : Vosk (modèle français) · **LLM** : Llama 3.2 3B via Ollama · **TTS** : pyttsx3 / gTTS
> - **Backend FastAPI** : orchestration, stockage des sessions, dashboard de supervision des conversations en direct
> - **Appels WebRTC** via LiveKit : agent Python, accès aux rooms par token, client web
>
> *Projet académique EPITA en équipe (2025) · Python, FastAPI, Ollama, Vosk, LiveKit*

## Prérequis

Assurez-vous d'avoir les outils suivants installés sur votre système :

*   **Python 3.10+** (l'environnement de développement recommandé est 3.11 ou 3.12, une version très récente comme 3.14 peut causer des problèmes de compatibilité avec certaines bibliothèques comme `pydub`).
*   **Git**
*   **Homebrew** (macOS) pour `portaudio` et `ffmpeg`.

## Configuration des Modèles et Services

### 1. Ollama (LLM)

Le backend utilise Ollama pour le modèle de langage. Vous devez avoir Ollama installé et en cours d'exécution.

*   **Installation d'Ollama :** Suivez les instructions sur [ollama.ai](https://ollama.ai/).
*   **Téléchargement du modèle :**
    ```bash
    ollama run llama3.2:3b
    ```
    Ollama doit tourner en arrière-plan (`ollama serve`) pour que le LLM soit accessible.

### 2. Modèle Vosk (ASR)

Le modèle de reconnaissance vocale français doit être présent.

*   **Téléchargement et installation :**
    ```bash
    mkdir -p models
    cd models
    curl -LO https://alphacephei.com/vosk/models/vosk-model-small-fr-0.22.zip
    unzip vosk-model-small-fr-0.22.zip
    mv vosk-model-small-fr-0.22 vosk-model-small-fr
    rm vosk-model-small-fr-0.22.zip
    cd ..
    ```

## Installation

1.  **Créer et activer un environnement virtuel Python :**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

2.  **Installer les dépendances système :**
    *   **PortAudio** (pour `pyaudio` sur macOS) :
        ```bash
        brew install portaudio
        ```
    *   **FFmpeg** (pour le traitement audio par `pydub`) :
        ```bash
        brew install ffmpeg
        ```

3.  **Installer les dépendances Python :**
    ```bash
    pip install -r requirements.txt
    pip install -r client/requirements.txt
    ```

## Exécution

1.  **Lancer le Backend :**
    Assurez-vous qu'Ollama est en cours d'exécution.
    ```bash
    ./start.sh
    ```
    Le backend FastAPI sera accessible sur `http://localhost:8000`.

    *   **Dashboard de supervision :** `http://localhost:8000/dashboard`
    *   **Documentation de l'API :** `http://localhost:8000/docs`

2.  **Lancer le Client de Test (Optionnel) :**
    Pour tester le flux audio bidirectionnel (micro -> serveur -> haut-parleurs) :
    ```bash
    python client/client.py
    ```
    Parlez dans votre micro une fois le client connecté.

## LiveKit Integration (WebRTC Audio)

Le projet supporte désormais les appels audio en temps réel via WebRTC grâce à LiveKit.

### Configuration LiveKit

1.  **Créer un fichier `.env`** à la racine du projet (utilisez `.env.example` comme modèle) :
    ```bash
    cp .env.example .env
    ```

2.  **Configurer les variables d'environnement** dans `.env` :
    ```
    LIVEKIT_URL=wss://your-livekit-server.livekit.cloud
    LIVEKIT_API_KEY=your_api_key
    LIVEKIT_API_SECRET=your_api_secret
    ```
    
    Vous pouvez obtenir des credentials gratuits sur [LiveKit Cloud](https://cloud.livekit.io/).

### Démarrage avec LiveKit

1.  **Lancer le backend FastAPI** (comme d'habitude) :
    ```bash
    ./start.sh
    ```

2.  **Lancer l'agent LiveKit** dans un autre terminal :
    ```bash
    source .venv/bin/activate
    python run_livekit_agent.py dev
    ```
    
    Options disponibles :
    - `dev` : Mode développement avec rechargement automatique
    - `start` : Mode production
    - `connect` : Connexion directe à une room spécifique

3.  **Accéder au client web LiveKit** :
    Ouvrez `http://localhost:8000/static/livekit.html` dans votre navigateur.
    
    - Entrez un nom de room et un nom d'utilisateur
    - Cliquez sur "Connect"
    - Utilisez le bouton microphone pour parler

### API LiveKit

Les endpoints suivants sont disponibles :

- `POST /livekit/token` : Génère un token d'accès pour rejoindre une room
- `GET /livekit/rooms` : Liste toutes les rooms actives
- `DELETE /livekit/rooms/{room_name}` : Supprime une room

### Architecture LiveKit

```
┌─────────────────┐    WebRTC    ┌─────────────────┐
│  Client Web     │◄────────────►│  LiveKit Cloud  │
│  (livekit.html) │              │  Server         │
└─────────────────┘              └────────┬────────┘
                                          │
                                          │ WebSocket
                                          ▼
                                 ┌─────────────────┐
                                 │  LiveKit Agent  │
                                 │  (Python)       │
                                 └────────┬────────┘
                                          │
                    ┌─────────────────────┼─────────────────────┐
                    ▼                     ▼                     ▼
           ┌───────────────┐    ┌───────────────┐    ┌───────────────┐
           │   Vosk ASR    │    │  Ollama LLM   │    │  pyttsx3 TTS  │
           │   (French)    │    │  (llama3.2)   │    │               │
           └───────────────┘    └───────────────┘    └───────────────┘
```

## En cas de soucis

*   Si le serveur affiche "AI backend unavailable", vérifiez que Vosk est installé correctement et qu'Ollama tourne avec le bon modèle.
*   En cas d'erreurs liées à l'audio, assurez-vous que `portaudio` et `ffmpeg` sont bien installés et accessibles dans votre PATH.
*   Si vous rencontrez des problèmes avec `pydub` ou `pyaudio`, vérifiez votre version de Python. Une version 3.13 ou ultérieure peut nécessiter des ajustements spécifiques ou l'utilisation de `audioop-lts`.
*   **LiveKit** : Si l'agent ne se connecte pas, vérifiez vos credentials dans `.env` et que le serveur LiveKit est accessible.
