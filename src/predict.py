"""Predict one next token for a seed phrase."""
import argparse,json,tensorflow as tf
from tensorflow.keras.preprocessing.text import tokenizer_from_json
def main():
 p=argparse.ArgumentParser(); p.add_argument("--seed",required=True); a=p.parse_args()
 tok=tokenizer_from_json(open("models/tokenizer.json",encoding="utf-8").read()); cfg=json.load(open("models/config.json"))
 ids=tok.texts_to_sequences([a.seed.lower()])[0]
 if not ids: raise SystemExit("No known tokens in seed phrase.")
 ids=ids[-cfg["seq_len"]:]; ids=[0]*(cfg["seq_len"]-len(ids))+ids
 probs=tf.keras.models.load_model("models/next_word.keras").predict([ids],verbose=0)[0]
 idx=int(probs.argmax()); print(next((w for w,i in tok.word_index.items() if i==idx),"<unknown>"))
if __name__=="__main__": main()
