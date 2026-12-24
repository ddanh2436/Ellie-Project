FROM ./ellie-g4-q4_k_m.gguf
# Dùng bộ định dạng Gemma 4 dựng sẵn của Ollama (giống gemma4:e4b gốc), không cần tự viết TEMPLATE
RENDERER gemma4
PARSER gemma4
