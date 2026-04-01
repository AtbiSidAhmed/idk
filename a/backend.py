from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx
import json
import os

app = FastAPI()

# Allow frontend to communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- GROQ API CONFIGURATION ---
# Put your API key here or set it as an environment variable
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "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")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = "llama3-8b-8192" # Extremely fast and free on Groq

# Simple Memory: store conversation history locally
conversation_history = []

SYSTEM_PROMPT = """You are a professional, polite, and efficient company receptionist.
Your job is to greet the caller, ask for their Name, Phone Number, and their Reason for calling.
Ask for one thing at a time naturally.
Keep your responses very short, natural, and conversational.
Do not act like an AI. Act like a real, helpful human receptionist."""

@app.post("/api/chat")
async def chat(request: dict):
    user_message = request.get("message")
    if not user_message:
        raise HTTPException(status_code=400, detail="Message is required")

    # Add user message to history
    conversation_history.append({"role": "user", "content": user_message})

    # Prepare format for Groq (Uses standard OpenAI message format)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(conversation_history)

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    try:
        # Call Groq API
        async with httpx.AsyncClient() as client:
            response = await client.post(
                GROQ_URL,
                headers=headers,
                json={
                    "model": MODEL_NAME,
                    "messages": messages,
                    "temperature": 0.5,
                    "max_tokens": 150
                },
                timeout=60.0
            )
            response.raise_for_status()
            data = response.json()
            ai_response = data["choices"][0]["message"]["content"].strip()
            
            # Save AI response to history
            conversation_history.append({"role": "assistant", "content": ai_response})
            return {"reply": ai_response}
    except Exception as e:
        print(f"Error connecting to Groq: {e}")
        return {"reply": "I'm sorry, I'm having trouble connecting to my system. Did you set the GROQ_API_KEY in backend.py?"}

@app.get("/api/extract")
async def extract_data():
    """Extract key information into JSON using AI"""
    if len(conversation_history) < 2:
        return {"status": "Need more conversation to extract data"}
        
    system_instruction = "Extract the caller's Name, Phone Number, and Reason for Calling from the conversation. Output ONLY a valid JSON object with keys: 'name', 'phone', 'reason'. If a piece of information is missing, put 'Unknown'."
    
    messages = [{"role": "system", "content": system_instruction}]
    messages.extend(conversation_history)
    
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                GROQ_URL,
                headers=headers,
                json={
                    "model": MODEL_NAME,
                    "messages": messages,
                    "response_format": {"type": "json_object"}, # Groq supports standard JSON mode!
                    "temperature": 0.0
                },
                timeout=60.0
            )
            response.raise_for_status()
            data = response.json()
            extracted_json_str = data["choices"][0]["message"]["content"]
            extracted_json = json.loads(extracted_json_str)
            return extracted_json
    except Exception as e:
        return {"error": str(e)}

@app.post("/api/clear")
async def clear_history():
    """Clears history when the page refreshes"""
    global conversation_history
    conversation_history.clear()
    return {"status": "Cleared"}
