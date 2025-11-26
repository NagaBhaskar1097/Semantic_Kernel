import gradio as gr
import asyncio
from datetime import datetime

from semantic_kernel import Kernel
from semantic_kernel.contents.chat_history import ChatHistory
from semantic_kernel.functions import kernel_function
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion
from semantic_kernel.connectors.ai.function_choice_behavior import FunctionChoiceBehavior
from semantic_kernel.connectors.ai.open_ai import OpenAIChatPromptExecutionSettings


# -----------------------------
# Plugins
# -----------------------------
class CalculatorPlugin:
    @kernel_function(name="add")
    def add(self, a: float, b: float):
        return a + b

    @kernel_function(name="subtract")
    def subtract(self, a: float, b: float):
        return a - b

    @kernel_function(name="multiply")
    def multiply(self, a: float, b: float):
        return a * b


class TimePlugin:
    @kernel_function(name="current_time")
    def get_time(self):
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class LightsPlugin:
    lights = {"bedroom": False, "hall": False, "kitchen": False}

    @kernel_function(name="set_light")
    def set_light(self, room: str, state: bool):
        self.lights[room] = state
        return f"{room} light turned {'ON' if state else 'OFF'}"

    @kernel_function(name="check_light")
    def check_light(self, room: str):
        return f"{room} light is {'ON' if self.lights.get(room, False) else 'OFF'}"


class FilesPlugin:
    @kernel_function(name="read_file")
    def read_file(self, filename: str):
        try:
            with open(filename, "r", encoding="utf-8") as f:
                return f.read()
        except:
            return "File not found."


# -----------------------------
# Semantic Kernel Setup
# -----------------------------
kernel = Kernel()

api_key = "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"

chat_service = OpenAIChatCompletion(
    ai_model_id="gpt-4o-mini",
    api_key=api_key
)
kernel.add_service(chat_service)

kernel.add_plugin(CalculatorPlugin(), "calculator")
kernel.add_plugin(TimePlugin(), "time")
kernel.add_plugin(LightsPlugin(), "lights")
kernel.add_plugin(FilesPlugin(), "files")

settings = OpenAIChatPromptExecutionSettings()
settings.function_choice_behavior = FunctionChoiceBehavior.Auto()

sk_history = ChatHistory()
sk_history.add_system_message("You are a friendly AI assistant.")


# -----------------------------
# Chat Handler
# -----------------------------
async def ask_ai(message: str):
    sk_history.add_user_message(message)

    response = await chat_service.get_chat_message_contents(
        chat_history=sk_history,
        settings=settings,
        kernel=kernel,
    )

    reply = response[0].content
    sk_history.add_assistant_message(reply)
    return reply


def process_message(message, message_history):
    # message_history is a list of dicts
    reply = asyncio.run(ask_ai(message))

    message_history.append({"role": "user", "content": message})
    message_history.append({"role": "assistant", "content": reply})

    return message_history


# -----------------------------
# Gradio UI
# -----------------------------

with gr.Blocks() as demo:

    # Full-screen styling + background
    gr.HTML("""
    <style>
        .gradio-container {
            max-width: 100% !important;
            margin: 0 !important;
            padding: 0 20px !important;
        }

        #chatbox {
            height: 75vh !important;         /* Full screen height */
            width: 100% !important;          /* Full width */
            background-color: #F0F4FF !important;
            border-radius: 12px;
            padding: 12px;
            overflow-y: auto;
        }

        #input-section {
            margin-top: 12px;
            width: 100%;
        }

        #textbox {
            width: 100%;
        }

        h2 {
            text-align: center;
            font-size: 32px;
            margin: 10px 0;
        }
    </style>
    """)

    gr.Markdown("<h2>Semantic Kernel Chat</h2>")

    chatbot = gr.Chatbot(elem_id="chatbox")

    with gr.Row(elem_id="input-section"):
        user_input = gr.Textbox(
            placeholder="Type your message...",
            show_label=False,
            elem_id="textbox"
        )

    # Reset textbox after entering message
    def handle_input(message, message_history):
        updated_history = process_message(message, message_history)
        return updated_history, ""  # textbox reset ✔

    # ENTER key to send
    user_input.submit(
        handle_input,
        inputs=[user_input, chatbot],
        outputs=[chatbot, user_input]
    )

demo.launch()

