# Client de Test Audio

Ce dossier contient un script Python simple pour tester le flux audio bidirectionnel avec le serveur.

## Pré-requis (macOS)

1.  **PortAudio** (nécessaire pour `pyaudio`) :
    ```bash
    brew install portaudio
    ```

2.  **Environnement Python** (recommandé d'utiliser un venv dédié ou celui du projet) :
    ```bash
    pip install -r requirements.txt
    ```

## Utilisation

1.  Assurez-vous que le serveur tourne (`./start.sh` à la racine du projet).
2.  Lancez le client :
    ```bash
    python client.py
    ```
3.  Parlez dans votre micro. Le serveur devrait transcrire votre voix, générer une réponse (LLM), et vous renvoyer l'audio (TTS) que vous entendrez.
