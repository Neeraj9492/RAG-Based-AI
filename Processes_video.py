import os
import subprocess
files=os.listdir("Videos")
for file in files:
    
    file_no=file.split(" - ")[0].split(".")
    file_name=file.split(" - ")[1]
    print(file_no,file_name)
    subprocess.run(["ffmpeg","-i",f"Videos/{file}",f"audios/{file_no}_{file_name}.mp3"])