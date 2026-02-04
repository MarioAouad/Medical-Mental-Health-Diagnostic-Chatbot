import sys
import warnings
from app.chatbot import MedicalChatbot
from app.conversation import Session


class FilteredStderr:
    """Filter out ZipFile exception messages from stderr"""
    def __init__(self, original_stderr):
        self.original_stderr = original_stderr
    
    def write(self, text):
        # Filter out ZipFile exception messages
        if "ZipFile.__del__" not in text and "zipfile.py" not in text:
            self.original_stderr.write(text)
    
    def flush(self):
        self.original_stderr.flush()


def main() -> None:
    # Suppress ZipFile cleanup warnings that appear during model loading
    warnings.filterwarnings("ignore", category=ResourceWarning)
    
    # Replace stderr with filtered version to suppress ZipFile exceptions
    original_stderr = sys.stderr
    sys.stderr = FilteredStderr(original_stderr)
    
    try:
        bot = MedicalChatbot()
        session = Session()
        print("Medical Chatbot - type your symptoms or concerns. Type 'quit' to exit.")
        while True:
            try:
                user = input("\nYou: ").strip()
            except KeyboardInterrupt:
                print("\n\nInterrupted. Type 'quit' to exit or continue with your message.")
                continue
            except EOFError:
                break
            if not user:
                continue
            if user.lower() in {"quit", "exit"}:
                break
            try:
                reply = bot.handle_turn(user, session)
                print("\nBot:")
                print(reply)
            except KeyboardInterrupt:
                print("\n\nInterrupted. Type 'quit' to exit or continue with your message.")
                continue
            except Exception as e:
                print(f"\nError: {e}")
                print("Please try again or type 'quit' to exit.")
    finally:
        sys.stderr = original_stderr


if __name__ == "__main__":
    main()
