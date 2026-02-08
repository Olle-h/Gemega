# Instruktioner för att starta appen lokalt med Git Bash

1. Skapa en ny fil i projektmappen som heter .env
2. Lägg till den här koden inuti filen: GEMINI_API_KEY=[DIN API NYCKEL]
Om du inte har någon nyckel, skapa en här. https://aistudio.google.com/api-keys
3. öppna projektmappen i Git Bash och skriv commandet: python -m venv .venv
4. Skriv commandet: source .venv/Scripts/activate
5. Skriv commandet: pip install -r requirements.txt
6. Skriv commandet: python -m pip install --upgrade pip
7. Kontrollera i din IDE att din interpreter/kernel pekar på din .venv
8. Skriv commandet: streamlit run gemega.py

Testad med python 3.11