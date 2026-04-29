"""Command-line entrypoint for the emotion detector."""

import argparse
import os
import tkinter as tk

from emotion_app import EmotionApp


def main():
    parser = argparse.ArgumentParser(description="Live Emotion Detector")
    parser.add_argument("--model", default="model.h5",
                        help="Path to the .h5 Keras weights file (default: model.h5)")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        print(f"[Warning] Model file not found: {args.model}")
        print("You can still launch the app and load the model via the UI.")

    root = tk.Tk()
    app  = EmotionApp(root, args.model)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.geometry("1060x680")
    root.mainloop()


if __name__ == "__main__":
    main()