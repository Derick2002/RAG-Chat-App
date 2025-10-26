import chainlit as cl
import requests

@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="Morning routine ideation",
            message="Can you help me create a personalized morning routine that would help increase my productivity throughout the day? Start by asking me about my current habits and what activities energize me in the morning.",
            icon="/public/idea.gif",
        ),

        cl.Starter(
            label="Explain superconductors",
            message="Explain superconductors like I'm five years old.",
            icon="/public/ai.gif",
        ),
        cl.Starter(
            label="Python script for daily email reports",
            message="Write a script to automate sending daily email reports in Python, and walk me through how I would set it up.",
            icon="/public/game.gif",
            command="code",
        ),
        cl.Starter(
            label="Text inviting friend to wedding",
            message="Write a text asking a friend to be my plus-one at a wedding next month. I want to keep it super short and casual, and offer an out.",
            icon="/public/note.gif",
        )
    ]

@cl.step(type="tool")
async def tool():
    # Simulate a running task
    await cl.sleep(5)

@cl.on_message
async def on_message(message: cl.Message):
    await tool()
    res = requests.post("https://8e703036b282.ngrok-free.app/chat", json={"prompt": message.content})
    reply = res.json()["response"]
    # reply = f"Your message: {message.content}"
    await cl.Message(reply).send()
