import pdb




with open('output/ReVerb20K/predict_LLM_ChatGPT.txt', 'r') as file:
    final_output=[]
    pred_scores_all = []
    pdb.set_trace()
    lines = file.readlines()
    iii=26
    while iii <= len(lines):
        if len(lines[iii].split('\t'))==5:
            final_output.append(lines[iii])
        else:
            pdb.set_trace()
        iii += 27

    pdb.set_trace()