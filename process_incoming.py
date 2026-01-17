import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import requests
import numpy as np
import joblib
def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

    embedding = r.json()["embeddings"] 
    return embedding
def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        #"model": "deepseek-r1",
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    })

    response = r.json()
    print(response)
    return response


df = joblib.load('embeddings.joblib')


incoming_query = input("Ask a Question: ")
question_embedding = create_embedding([incoming_query])[0] 


similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
#print(similarities)
top_results = 3
max_indx = similarities.argsort()[::-1][0:top_results]
#print(max_indx)
new_df = df.loc[max_indx] 
# print(new_df[["title", "number", "text"]])
prompt=f'''Hera are the videos,text,title start and end time that are relevant to the query:
         {new_df[["title", "number", "text","start","end"]].to_json()}
---------------------------------------------------
{incoming_query}
user can ask any question related to the above videos and their content.If the answer is not found in the videos,
respond with "I don't know". Be concise with your answers.'''

# for index,item in new_df.iterrows():
#     print(index,item['title'],item['number'],item['chunk_id'],item['start'],item['end'])

with open('prompt.txt','w') as f:
    f.write(prompt)
response = inference(prompt)["response"]
print(response)

with open("response.txt", "w") as f:
    f.write(response)