
import gradio as gr
import pickle
import numpy as np
 
# Load saved model
with open("model.pkl", "rb") as f:
    data = pickle.load(f)
tfidf = data["tfidf"]
clf   = data["clf"]
OPTIONS = ["A","B","C","D","E"]
 
def predict_mcq(question, opt_a, opt_b, opt_c, opt_d, opt_e):
    opts   = [opt_a, opt_b, opt_c, opt_d, opt_e]
    pairs  = [question + " [SEP] " + o for o in opts]
    X      = tfidf.transform(pairs)
    probas = clf.predict_proba(X)[:, 1]
    ranked = sorted(zip(OPTIONS, probas), key=lambda x: x[1], reverse=True)
    return "\n".join([f"{r[0]}: {r[1]:.3f}" for r in ranked[:3]])
 
demo = gr.Interface(
    fn=predict_mcq,
    inputs=[
        gr.Textbox(label="Question"),
        gr.Textbox(label="Option A"),
        gr.Textbox(label="Option B"),
        gr.Textbox(label="Option C"),
        gr.Textbox(label="Option D"),
        gr.Textbox(label="Option E"),
    ],
    outputs=gr.Textbox(label="Top 3 Predictions"),
    title="Smart MCQ Solver",
)
demo.launch()
