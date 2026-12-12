"""Train an LSTM next-token predictor on a plain-text corpus."""
import argparse
from pathlib import Path
import json
import numpy as np
import tensorflow as tf

DEMO=("machine learning helps computers learn patterns from data. "
      "deep learning uses neural networks to learn useful representations. "
      "natural language processing helps computers understand human language. "
      "data science combines statistics programming and domain knowledge. ")*20

def main():
 p=argparse.ArgumentParser(); p.add_argument("--corpus",default=""); p.add_argument("--epochs",type=int,default=100); p.add_argument("--seq-len",type=int,default=5); a=p.parse_args()
 text=Path(a.corpus).read_text(encoding="utf-8") if a.corpus else DEMO
 tok=tf.keras.preprocessing.text.Tokenizer(oov_token="<OOV>"); tok.fit_on_texts([text]); ids=tok.texts_to_sequences([text])[0]
 seq=[]
 for i in range(a.seq_len,len(ids)): seq.append(ids[i-a.seq_len:i+1])
 if len(seq)<10: raise SystemExit("Corpus too small; provide more text or reduce --seq-len.")
 arr=np.array(seq); X,y=arr[:,:-1],arr[:,-1]
 model=tf.keras.Sequential([tf.keras.layers.Embedding(len(tok.word_index)+1,64,input_length=a.seq_len),tf.keras.layers.LSTM(128),tf.keras.layers.Dense(len(tok.word_index)+1,activation="softmax")])
 model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
 model.fit(X,y,epochs=a.epochs,verbose=1)
 Path("models").mkdir(exist_ok=True); model.save("models/next_word.keras")
 Path("models/tokenizer.json").write_text(tok.to_json(),encoding="utf-8")
 Path("models/config.json").write_text(json.dumps({"seq_len":a.seq_len}),encoding="utf-8")
if __name__=="__main__": main()
