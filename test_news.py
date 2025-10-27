from transformers import pipeline
finbert = pipeline("sentiment-analysis", model="yiyanghkust/finbert-tone")

headline = "Gold price surges after weak CPI data"
result = finbert(headline)[0]
print(f"📰 {headline}")
print(f"Sentiment: {result['label']} ({result['score']:.2f})")
