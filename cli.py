from medbot import ChatEngine

bot = ChatEngine()
print("MediBot ready. Type 'quit' to exit, 'reset' to clear symptoms.\n")
while True:
    msg = input("You: ").strip()
    if msg.lower() in {"quit", "exit"}:
        break
    if msg.lower() == "reset":
        bot.reset(); print("Bot: Symptoms cleared.\n"); continue
    r = bot.reply(msg)
    print(f"Bot: {r['text']}\n   [intent={r['intent']} conf={r['confidence']:.2f}]\n")
