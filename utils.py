import numpy as np
import copy
import time

import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.cuda as cuda
import torch.optim as optim
import torch.nn.functional as F
from LLM import prediction, load_model, load_model_all
from LLM import get_prompt_head1, get_prompt_head2, get_prompt_head3
from LLM import get_prompt_tail1, get_prompt_tail2, get_prompt_tail3

import warnings
warnings.filterwarnings("ignore")
import pdb
import statistics

import json

def extract_data_from_txt(file_path):
    # 初始化空的列表来存储数据
    H_Rank_mention = []
    H_Rank_mention_edit = []
    T_Rank_mention = []
    T_Rank_mention_edit =[]

    with open(file_path, 'r') as file:
        lines = file.readlines()

    # 变量控制是否处于读取“head”或“tail”之后
    is_reading_head = False
    is_reading_tail = False

    # 遍历每一行
    for i, line in enumerate(lines):
        line = line.strip()  # 去除行首和行尾的空白字符

        if line == 'head':  # 遇到"head"时
            is_reading_head = True
            continue  # 跳过"head"本身
        elif line == 'tail':  # 遇到"tail"时
            is_reading_tail = True
            continue  # 跳过"tail"本身

        # 处理“head”后面的两行
        if is_reading_head:
            # 第一行存储为H_Rank_mention
            H_Rank_mention = list(map(int, lines[i].strip().strip('[]').split(', ')))
            # 第二行存储为H_Rank_mention_edit
            H_Rank_mention_edit = list(map(int, lines[i + 1].strip().strip('[]').split(', ')))
            is_reading_head = False  # 重置状态，停止读取

        # 处理“tail”后面的两行
        if is_reading_tail:
            # 第一行存储为H_Rank_mention
            T_Rank_mention = list(map(int, lines[i].strip().strip('[]').split(', ')))
            # 第二行存储为H_Rank_mention_edit
            T_Rank_mention_edit = list(map(int, lines[i + 1].strip().strip('[]').split(', ')))
            is_reading_tail = False  # 重置状态，停止读取

    return H_Rank_mention, H_Rank_mention_edit, T_Rank_mention, T_Rank_mention_edit


def evaluate_final_withLLM_relationtype(entTotal, num_rels, test_trips, args, data, output_path,
                                        H_Rank_mention_edit, T_Rank_mention_edit, relid2type):
    ents = torch.arange(0, entTotal, dtype=torch.long)
    rel_id = torch.arange(0, num_rels, dtype=torch.long)

    H_Rank_1_1 = []
    H_inv_Rank_1_1 = []
    H_Hits_1_1 = np.zeros((len(args.Hits)))

    H_Rank_1_M = []
    H_inv_Rank_1_M = []
    H_Hits_1_M = np.zeros((len(args.Hits)))

    H_Rank_M_1 = []
    H_inv_Rank_M_1 = []
    H_Hits_M_1 = np.zeros((len(args.Hits)))

    H_Rank_M_M = []
    H_inv_Rank_M_M = []
    H_Hits_M_M = np.zeros((len(args.Hits)))



    T_Rank_1_1 = []
    T_inv_Rank_1_1 = []
    T_Hits_1_1 = np.zeros((len(args.Hits)))

    T_Rank_1_M = []
    T_inv_Rank_1_M = []
    T_Hits_1_M = np.zeros((len(args.Hits)))

    T_Rank_M_1 = []
    T_inv_Rank_M_1 = []
    T_Hits_M_1 = np.zeros((len(args.Hits)))

    T_Rank_M_M = []
    T_inv_Rank_M_M = []
    T_Hits_M_M = np.zeros((len(args.Hits)))


    head = test_trips[:, 0]
    rel = test_trips[:, 1]
    tail = test_trips[:, 2]
    id2ent = data.id2ent
    id2rel = data.id2rel
    true_clusts_ent = data.true_clusts
    entid2clustid = data.entid2clustid
    ent_filter = data.label_filter
    bs = args.batch_size

    head_index = 0
    tail_index = 0
    for j in range(test_trips.shape[0]):
        if j % 2 == 1:
            # pdb.set_trace()
            # tail_j_text = data.id2ent[head[j]]
            # rel_j_text = data.id2rel[rel[j]][9:]

            H_r_mention = H_Rank_mention_edit[head_index]
            type = relid2type[rel[j]]
            if type == '1-1':
                H_Rank_1_1.append(H_r_mention)
                H_inv_Rank_1_1.append(1 / H_r_mention)

                hits = np.ones((len(args.Hits)))
                for i, r in enumerate(args.Hits):
                    if H_r_mention > r:
                        hits[i] = 0
                    else:
                        break
                H_Hits_1_1 += hits
            elif type == '1-M':
                H_Rank_1_M.append(H_r_mention)
                H_inv_Rank_1_M.append(1 / H_r_mention)

                hits = np.ones((len(args.Hits)))
                for i, r in enumerate(args.Hits):
                    if H_r_mention > r:
                        hits[i] = 0
                    else:
                        break
                H_Hits_1_M += hits
            elif type == 'M-1':
                H_Rank_M_1.append(H_r_mention)
                H_inv_Rank_M_1.append(1 / H_r_mention)

                hits = np.ones((len(args.Hits)))
                for i, r in enumerate(args.Hits):
                    if H_r_mention > r:
                        hits[i] = 0
                    else:
                        break
                H_Hits_M_1 += hits
            elif type == 'M-M':
                H_Rank_M_M.append(H_r_mention)
                H_inv_Rank_M_M.append(1 / H_r_mention)

                hits = np.ones((len(args.Hits)))
                for i, r in enumerate(args.Hits):
                    if H_r_mention > r:
                        hits[i] = 0
                    else:
                        break
                H_Hits_M_M += hits

            head_index += 1

        else:
            head_j_text = data.id2ent[head[j]]
            rel_j_text = data.id2rel[rel[j]]

            T_r_mention = T_Rank_mention_edit[tail_index]
            type = relid2type[rel[j]]

            if type == '1-1':
                T_Rank_1_1.append(T_r_mention)
                T_inv_Rank_1_1.append(1 / T_r_mention)

                hits = np.ones((len(args.Hits)))
                for i, r in enumerate(args.Hits):
                    if T_r_mention > r:
                        hits[i] = 0
                    else:
                        break
                T_Hits_1_1 += hits
            elif type == '1-M':
                T_Rank_1_M.append(T_r_mention)
                T_inv_Rank_1_M.append(1 / T_r_mention)

                hits = np.ones((len(args.Hits)))
                for i, r in enumerate(args.Hits):
                    if T_r_mention > r:
                        hits[i] = 0
                    else:
                        break
                T_Hits_1_M += hits
            elif type == 'M-1':
                T_Rank_M_1.append(T_r_mention)
                T_inv_Rank_M_1.append(1 / T_r_mention)

                hits = np.ones((len(args.Hits)))
                for i, r in enumerate(args.Hits):
                    if T_r_mention > r:
                        hits[i] = 0
                    else:
                        break
                T_Hits_M_1 += hits
            elif type == 'M-M':
                T_Rank_M_M.append(T_r_mention)
                T_inv_Rank_M_M.append(1 / T_r_mention)

                hits = np.ones((len(args.Hits)))
                for i, r in enumerate(args.Hits):
                    if T_r_mention > r:
                        hits[i] = 0
                    else:
                        break
                T_Hits_M_M += hits

            # pdb.set_trace()
            tail_index += 1



    with open(output_path + '/result_LLM.txt', 'a', encoding='utf-8') as f:
        f.write('***********************************************\n')
        f.write(str(np.mean(np.array(H_Rank_1_1))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_1_1))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_1_1[i] / len(H_Rank_1_1)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_1_1))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_1_1))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_1_1[i] / len(T_Rank_1_1)) + '\t')
        f.write('\n')
        f.write('***********************************************\n')

        f.write(str(np.mean(np.array(H_Rank_1_M))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_1_M))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_1_M[i] / len(H_Rank_1_M)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_1_M))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_1_M))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_1_M[i] / len(T_Rank_1_M)) + '\t')
        f.write('\n')
        f.write('***********************************************\n')

        f.write(str(np.mean(np.array(H_Rank_M_1))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_M_1))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_M_1[i] / len(H_Rank_M_1)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_M_1))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_M_1))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_M_1[i] / len(T_Rank_M_1)) + '\t')
        f.write('\n')
        f.write('***********************************************\n')

        f.write(str(np.mean(np.array(H_Rank_M_M))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_M_M))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_M_M[i] / len(H_Rank_M_M)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_M_M))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_M_M))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_M_M[i] / len(T_Rank_M_M)) + '\t')
        f.write('\n')
        f.write('***********************************************\n')




def seq_batch(phrase_id, phrase_all, phrase_len_all, args):
    # pdb.set_trace()
    phrase_batch = phrase_all[phrase_id]
    phrase_len = phrase_len_all[phrase_id]

    phrase_batch = Variable(phrase_batch)
    phrase_len = Variable(phrase_len)

    if args.use_cuda:
        phrase_batch = phrase_batch.cuda()
        phrase_len = phrase_len.cuda()

    return phrase_batch, phrase_len


def get_next_batch(id_list, data, args, train):
    entTotal = args.num_nodes
    samples = []
    labels = np.zeros((len(id_list),entTotal))
    for i in range(len(id_list)):
        trip = train[id_list[i]]
        samples.append([trip[0],trip[1]])
        pos_ids = list(data.label_graph[(trip[0],trip[1])])
        labels[i][pos_ids] = 1

    samples = np.array(samples)
    # pdb.set_trace()
    # e_batch, e_len = seq_batch(samples[:, 0], args, data.ent2word)
    # r_batch, r_len = seq_batch(samples[:, 1], args, data.rel2word)

    e_batch, e_len = seq_batch(samples[:, 0], data.ent_phrase_all, data.ent_phrase_len_all, args)
    r_batch, r_len = seq_batch(samples[:, 1], data.rel_phrase_all, data.rel_phrase_len_all, args)

    return samples,labels, e_batch, e_len, r_batch, r_len

def get_next_batch_test(head, rel, args, data):
    samples = []
    for i in range(len(head)):
        # pdb.set_trace()
        trip = [head[i], rel[i]]
        samples.append([trip[0],trip[1]])

    samples = np.array(samples)
    # e_batch, e_len = seq_batch(samples[:, 0], args, data.ent2word)
    # r_batch, r_len = seq_batch(samples[:, 1], args, data.rel2word)
    e_batch, e_len = seq_batch(samples[:, 0], data.ent_phrase_all, data.ent_phrase_len_all, args)
    r_batch, r_len = seq_batch(samples[:, 1], data.rel_phrase_all, data.rel_phrase_len_all, args)

    return samples, e_batch, e_len, r_batch, r_len

def get_rank_entity(scores, tail, Hits, entid2clustid, filter_clustID):
    hits = np.ones((len(Hits)))
    scores = np.argsort(scores)
    rank = 1
    for i in range(scores.shape[0]):
        if scores[i] == tail:
            break
        else:
            if entid2clustid[scores[i]] not in filter_clustID:
                rank += 1
    for i,r in enumerate(Hits):
        if rank>r: hits[i]=0
        else: break
    return rank,hits

def get_rank_mention(scores,clust,Hits,entid2clustid,filter_clustID):
    hits = np.ones((len(Hits)))
    rank = 1
    high_rank_clust = set()
    # pdb.set_trace()
    for i in range(scores.shape[0]):
        if scores[i] in clust: break
        else:
            if entid2clustid[scores[i]] not in high_rank_clust and entid2clustid[scores[i]] not in filter_clustID:
                rank+=1
                high_rank_clust.add(entid2clustid[scores[i]])
    for i,r in enumerate(Hits):
        if rank>r: hits[i]=0
        else: break
    return rank,hits

def evaluate(model, entTotal, num_rels, test_trips, args, data):
    ents = torch.arange(0, entTotal, dtype=torch.long)
    rel_id = torch.arange(0, num_rels, dtype=torch.long)
    H_Rank = []
    H_inv_Rank = []
    H_Hits = np.zeros((len(args.Hits)))
    T_Rank = []
    T_inv_Rank = []
    T_Hits = np.zeros((len(args.Hits)))
    head = test_trips[:,0]
    rel = test_trips[:,1]
    tail = test_trips[:,2]
    id2ent = data.id2ent
    id2rel = data.id2rel
    true_clusts = data.true_clusts
    entid2clustid = data.entid2clustid
    ent_filter = data.label_filter
    bs = args.batch_size

    if args.use_cuda: 
        ents = ents.cuda()
        rel_id = rel_id.cuda()
    
    test_scores = np.zeros((test_trips.shape[0],entTotal))
    n_batches = int(test_trips.shape[0]/bs) + 1

    for i in range(n_batches):
        ent = head[i * bs:min((i + 1) * bs, test_trips.shape[0])]
        r = rel[i * bs:min((i + 1) * bs, test_trips.shape[0])]
        samples, e_batch, e_len, r_batch, r_len = get_next_batch_test(ent, r, args, data)
        samples = Variable(torch.from_numpy(samples))
        if args.use_cuda:
            samples = samples.cuda()
        scores = model.get_embed_my(samples, ents, e_batch, e_len, r_batch, r_len)
        # print(scores.size())
        test_scores[i * bs:min((i + 1) * bs, test_trips.shape[0]), :] = scores.cpu().data.numpy()
        
    for j in range(test_trips.shape[0]):
        print("Evaluation Phase: sample {}/{} total samples".format(j + 1,test_trips.shape[0]),end="\r")
        sample_scores = -test_scores[j,:]
        t_clust = set(true_clusts[tail[j]])
        
        _filter = []
        if (head[j],rel[j]) in ent_filter: _filter = ent_filter[(head[j],rel[j])]

        if j % 2 == 1:
            H_r, H_h = get_rank_entity(sample_scores, tail[j], args.Hits, entid2clustid, _filter)
            H_Rank.append(H_r)
            H_inv_Rank.append(1 / H_r)
            H_Hits += H_h
        else:
            T_r, T_h = get_rank_entity(sample_scores, tail[j], args.Hits, entid2clustid, _filter)
            T_Rank.append(T_r)
            T_inv_Rank.append(1 / T_r)
            T_Hits += T_h

    print("Mean Rank: Head = {}  Tail = {}  Avg = {}"
          .format(np.mean(np.array(H_Rank)),np.mean(np.array(T_Rank)),(np.mean(np.array(H_Rank)) + np.mean(np.array(T_Rank)))/2))
    print("MRR: Head = {}  Tail = {}  Avg = {}"
          .format(np.mean(np.array(H_inv_Rank)),np.mean(np.array(T_inv_Rank)),(np.mean(np.array(H_inv_Rank)) + np.mean(np.array(T_inv_Rank)))/2))
    
    for i,hits in enumerate(args.Hits):
        print("Hits@{}: Head = {}  Tail={}  Avg = {}"
              .format(hits,H_Hits[i]/len(H_Rank),T_Hits[i]/len(H_Rank),(H_Hits[i] + T_Hits[i])/(2*len(H_Rank))))

    return (H_Hits[0] + T_Hits[0]) / (len(H_Rank)+len(T_Rank)), \
           (H_Hits[1] + T_Hits[1]) / (len(H_Rank)+len(T_Rank)), \
           (H_Hits[2] + T_Hits[2]) / (len(H_Rank)+len(T_Rank))



def evaluate_final(model, entTotal, num_rels, test_trips, args, data, output_path):
    ents = torch.arange(0, entTotal, dtype=torch.long)
    rel_id = torch.arange(0, num_rels, dtype=torch.long)
    H_Rank = []
    H_inv_Rank = []
    H_Hits = np.zeros((len(args.Hits)))

    T_Rank = []
    T_inv_Rank = []
    T_Hits = np.zeros((len(args.Hits)))

    H_Rank_mention = []
    H_inv_Rank_mention = []
    H_Hits_mention = np.zeros((len(args.Hits)))

    T_Rank_mention = []
    T_inv_Rank_mention = []
    T_Hits_mention = np.zeros((len(args.Hits)))


    head = test_trips[:, 0]
    rel = test_trips[:, 1]
    tail = test_trips[:, 2]
    id2ent = data.id2ent
    id2rel = data.id2rel
    true_clusts_ent = data.true_clusts
    entid2clustid = data.entid2clustid
    ent_filter = data.label_filter
    bs = args.batch_size

    if args.use_cuda:
        ents = ents.cuda()
        rel_id = rel_id.cuda()

    test_scores = np.zeros((test_trips.shape[0], entTotal))
    n_batches = int(test_trips.shape[0] / bs) + 1
    for i in range(n_batches):
        ent = head[i * bs:min((i + 1) * bs, test_trips.shape[0])]
        r = rel[i * bs:min((i + 1) * bs, test_trips.shape[0])]

        samples, e_batch, e_len, r_batch, r_len = get_next_batch_test(ent, r, args, data)
        samples = Variable(torch.from_numpy(samples))
        if args.use_cuda:
            samples = samples.cuda()
        scores = model.get_embed_my(samples, ents, e_batch, e_len, r_batch, r_len)
        test_scores[i * bs:min((i + 1) * bs, test_trips.shape[0]), :] = scores.cpu().data.numpy()

    # for j in range(test_trips.shape[0]):
    for j in range(10):
        print("Evaluation Phase: sample {}/{} total samples".format(j + 1, test_trips.shape[0]), end="\r")
        sample_scores = -test_scores[j, :]
        sample_scores = np.argsort(sample_scores)

        _filter = []
        if (head[j], rel[j]) in ent_filter: _filter = ent_filter[(head[j], rel[j])]

        if j % 2 == 1:
            # H_r, H_h = get_rank_entity(sample_scores, tail[j], args.Hits, entid2clustid, _filter)
            # H_Rank.append(H_r)
            # H_inv_Rank.append(1 / H_r)
            # H_Hits += H_h

            H_t_clust_mention = set(true_clusts_ent[tail[j]])
            H_r_mention, H_h_mention = get_rank_mention(sample_scores, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention.append(H_r_mention)
            H_inv_Rank_mention.append(1 / H_r_mention)
            H_Hits_mention += H_h_mention


        else:
            # T_r, T_h = get_rank_entity(sample_scores, tail[j], args.Hits, entid2clustid, _filter)
            # T_Rank.append(T_r)
            # T_inv_Rank.append(1 / T_r)
            # T_Hits += T_h

            T_t_clust_mention = set(true_clusts_ent[tail[j]])
            T_r_mention, T_h_mention = get_rank_mention(sample_scores, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention.append(T_r_mention)
            T_inv_Rank_mention.append(1 / T_r_mention)
            T_Hits_mention += T_h_mention


    with open(output_path + '/result.txt', 'a', encoding='utf-8') as f:
        # f.write(str(np.mean(np.array(H_Rank))) + '\t')
        # f.write(str(np.mean(np.array(H_inv_Rank))) + '\t')
        # for i, hits in enumerate(args.Hits):
        #     f.write(str(H_Hits[i] / len(H_Rank))+ '\t')
        # f.write('\n')
        # f.write(str(np.mean(np.array(T_Rank))) + '\t')
        # f.write(str(np.mean(np.array(T_inv_Rank))) + '\t')
        # for i, hits in enumerate(args.Hits):
        #     f.write(str(T_Hits[i] / len(T_Rank)) + '\t')
        # f.write('\n')

        f.write(str(np.mean(np.array(H_Rank_mention))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention[i] / len(H_Rank_mention)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention[i] / len(T_Rank_mention)) + '\t')
        f.write('\n')

        f.write('***********************************************\n')


def after_prediction(args, data, key_sample_scores, prompt, max_num, LLMname_key, pipeline=None, terminators=None):
    pred_scores = []
    pred_key_value = {}
    pred = prediction(args, prompt, LLMname_key, pipeline, terminators)
    # print(pred)
    # pdb.set_trace()
    pred_list = pred.split("\n")
    if len(pred_list) == max_num:
        # num_pp = 0
        for pp in pred_list:
            try:
                key = pp.split(":")[1].strip()
                value = float(pp.split(":")[2].strip())
            except Exception as error:
                # print(error)
                return [], pred
            pred_key_value[key] = value
            # if pp.split(":")[1]==data.id2ent[temp_sample_scores[num_pp]]:
            #     pred_scores.append(-float(pp.split(":")[2]))
            # else:
            #     print("***luanle***")
            #     pdb.set_trace()
            # num_pp += 1
        # pdb.set_trace()
        for key in key_sample_scores:
            # key = data.id2ent[pp_id]
            if key not in pred_key_value:
                # print("***key not in pred_key_value***")
                # pdb.set_trace()
                return [], pred
            value = pred_key_value[key]
            pred_scores.append(value)
        # pdb.set_trace()
    # else:
    #     print("len(pred_list) != " + str(max_num))
    return pred_scores, pred


def after_prediction3(args, data, key_sample_scores, prompt, max_num=1, pipeline=None, terminators=None):
    pred_scores = []
    pred_key_value = {}
    if 'llama3' in args.LLMname:
        pred = prediction(args, prompt, pipeline, terminators)
    else:
        pred = prediction(args, prompt)
    # pdb.set_trace()
    if pred not in key_sample_scores:
        return pred_scores, pred
    else:
        for key in key_sample_scores:
            # key = data.id2ent[pp_id]
            if key == pred:
                # pdb.set_trace()
                pred_scores.append(1)
            else:
                pred_scores.append(0)
    return pred_scores, pred


def MaxMinNormalization(x):
    Min = np.min(x)
    Max = np.max(x)
    output = (x - Min) / (Max - Min)
    return output


def softmax(x):
    # 对输入数据进行指数运算
    exp_x = np.exp(x)

    # 对指数运算后的结果进行归一化
    s = exp_x / np.sum(exp_x, axis=0)

    return s


def multiple_pred(pred_score_embed, pred_scores_list, sample_scores, sample_scores_edit, start_id):
    # pdb.set_trace()
    pred_scores_final = softmax(pred_score_embed)
    for pred_score in pred_scores_list:
        if len(pred_score) !=0:
            pred_score = np.array(pred_score)
            pred_score = softmax(pred_score)
            pred_scores_final = pred_scores_final + pred_score

    pred_scores_pos = np.argsort(-pred_scores_final)

    for index, pos in enumerate(pred_scores_pos):
        # print(index+start_id)
        # print("**************"+str(pos+start_id))
        sample_scores_edit[index+start_id] = sample_scores[pos+start_id]

    return sample_scores_edit


def get_pred_score_embed(temp_sample_scores, sample_scores_nosort):
    # pdb.set_trace()
    pred_score_embed=[]
    for key in temp_sample_scores:
        pred_score_embed.append(sample_scores_nosort[key])

    pred_score_embed=np.array(pred_score_embed)
    pred_score_embed=np.max(pred_score_embed)-pred_score_embed
    # pdb.set_trace()
    return pred_score_embed



def get_LLM_scores_head(j, sample_scores, sample_scores_edit, sample_scores_nosort, rel_j_text, tail_j_text, json_result, args, data, pipeline, terminators, max_num):
    # pdb.set_trace()
    temp_sample_scores = sample_scores[:max_num]

    pred_score_embed = get_pred_score_embed(temp_sample_scores, sample_scores_nosort)

    prompt1, key_sample_scores1 = get_prompt_head1(temp_sample_scores, rel_j_text, tail_j_text, data)
    pred_scores1, pred1 = after_prediction(args, data, key_sample_scores1, prompt1, max_num, pipeline, terminators)

    prompt2, key_sample_scores2 = get_prompt_head2(temp_sample_scores, rel_j_text, tail_j_text, data)
    pred_scores2, pred2 = after_prediction(args, data, key_sample_scores2, prompt2, max_num, pipeline, terminators)

    prompt3, key_sample_scores3 = get_prompt_head3(temp_sample_scores, rel_j_text, tail_j_text, data)
    pred_scores3, pred3 = after_prediction3(args, data, key_sample_scores3, prompt3, max_num, pipeline, terminators)

    sample_scores_edit = multiple_pred(pred_score_embed, pred_scores1, pred_scores2, pred_scores3, sample_scores, sample_scores_edit)
    # pdb.set_trace()
    json_result[j].append(pred_score_embed.tolist())
    json_result[j].append(pred_scores1)
    json_result[j].append(pred_scores2)
    json_result[j].append(pred_scores3)
    return sample_scores_edit, json_result


def get_LLM_scores_tail(j, sample_scores, sample_scores_edit, sample_scores_nosort, rel_j_text, head_j_text, json_result, args, data, pipeline, terminators, max_num):
    # pdb.set_trace()
    temp_sample_scores = sample_scores[:max_num]

    pred_score_embed = get_pred_score_embed(temp_sample_scores, sample_scores_nosort)

    prompt1, key_sample_scores1 = get_prompt_tail1(temp_sample_scores, rel_j_text, head_j_text, data)
    pred_scores1, pred1 = after_prediction(args, data, key_sample_scores1, prompt1, max_num, pipeline, terminators)

    prompt2, key_sample_scores2 = get_prompt_tail2(temp_sample_scores, rel_j_text, head_j_text, data)
    pred_scores2, pred2 = after_prediction(args, data, key_sample_scores2, prompt2, max_num, pipeline, terminators)

    prompt3, key_sample_scores3 = get_prompt_tail3(temp_sample_scores, rel_j_text, head_j_text, data)
    pred_scores3, pred3 = after_prediction3(args, data, key_sample_scores3, prompt3, max_num, pipeline, terminators)

    sample_scores_edit = multiple_pred(pred_score_embed, pred_scores1, pred_scores2, pred_scores3, sample_scores, sample_scores_edit)
    json_result[j].append(pred_score_embed.tolist())
    json_result[j].append(pred_scores1)
    json_result[j].append(pred_scores2)
    json_result[j].append(pred_scores3)

    return sample_scores_edit, json_result





def get_LLM_scores_predict(j, sample_scores, sample_scores_edit, json_result_base, max_num):
    # pdb.set_trace()
    # temp_sample_scores = sample_scores[:max_num]

    json_result_base_j = json_result_base[str(j)]

    pred_score_embed = json_result_base_j[0]
    pred_scores1 = json_result_base_j[1]
    pred_scores2 = json_result_base_j[2]
    pred_scores3 = json_result_base_j[3]

    sample_scores_edit = multiple_pred(pred_score_embed, pred_scores1, pred_scores2, pred_scores3, sample_scores, sample_scores_edit)
    return sample_scores_edit

def LLM_predict_head(start_id, max_num, sample_scores, sample_scores_nosort,sample_scores_edit, rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args):
    # if start_id == 0:
    #     pdb.set_trace()
    temp_sample_scores = sample_scores[start_id:start_id+max_num]
    pred_score_embed = get_pred_score_embed(temp_sample_scores, sample_scores_nosort)
    prompt1, key_sample_scores1 = get_prompt_head1(temp_sample_scores, rel_j_text, tail_j_text, data)
    prompt2, key_sample_scores2 = get_prompt_head2(temp_sample_scores, rel_j_text, tail_j_text, data)
    pred_scores_list = []
    for LLMname_key in pipeline_dict:
        pipeline = pipeline_dict[LLMname_key]
        terminators = terminators_dict[LLMname_key]
        pred_scores1, pred1 = after_prediction(args, data, key_sample_scores1, prompt1, max_num, LLMname_key, pipeline, terminators)
        pred_scores2, pred2 = after_prediction(args, data, key_sample_scores2, prompt2, max_num, LLMname_key, pipeline, terminators)
        pred_scores_list.append(pred_scores1)
        pred_scores_list.append(pred_scores2)
    # if start_id == 0:
    #     pdb.set_trace()
    sample_scores_edit = multiple_pred(pred_score_embed, pred_scores_list, sample_scores, sample_scores_edit, start_id)
    return sample_scores_edit

def LLM_predict_tail(start_id, max_num, sample_scores, sample_scores_nosort,sample_scores_edit, rel_j_text, head_j_text, data, pipeline_dict, terminators_dict, args):
    # if start_id==0:
    #     pdb.set_trace()
    temp_sample_scores = sample_scores[start_id:start_id+max_num]
    pred_score_embed = get_pred_score_embed(temp_sample_scores, sample_scores_nosort)
    prompt1, key_sample_scores1 = get_prompt_tail1(temp_sample_scores, rel_j_text, head_j_text, data)
    prompt2, key_sample_scores2 = get_prompt_tail2(temp_sample_scores, rel_j_text, head_j_text, data)
    pred_scores_list = []
    for LLMname_key in pipeline_dict:
        pipeline = pipeline_dict[LLMname_key]
        terminators = terminators_dict[LLMname_key]
        pred_scores1, pred1 = after_prediction(args, data, key_sample_scores1, prompt1, max_num, LLMname_key, pipeline, terminators)
        pred_scores2, pred2 = after_prediction(args, data, key_sample_scores2, prompt2, max_num, LLMname_key, pipeline, terminators)
        pred_scores_list.append(pred_scores1)
        pred_scores_list.append(pred_scores2)
    # if start_id == 0:
    #     pdb.set_trace()
    sample_scores_edit = multiple_pred(pred_score_embed, pred_scores_list, sample_scores, sample_scores_edit, start_id)
    return sample_scores_edit

def evaluate_final_withLLM(model, entTotal, num_rels, test_trips, args, data, output_path):
    ents = torch.arange(0, entTotal, dtype=torch.long)
    rel_id = torch.arange(0, num_rels, dtype=torch.long)

    H_Rank_mention = []
    H_inv_Rank_mention = []
    H_Hits_mention = np.zeros((len(args.Hits)))

    H_Rank_mention_edit = []
    H_inv_Rank_mention_edit = []
    H_Hits_mention_edit = np.zeros((len(args.Hits)))

    T_Rank_mention = []
    T_inv_Rank_mention = []
    T_Hits_mention = np.zeros((len(args.Hits)))

    T_Rank_mention_edit = []
    T_inv_Rank_mention_edit = []
    T_Hits_mention_edit = np.zeros((len(args.Hits)))

    head = test_trips[:, 0]
    rel = test_trips[:, 1]
    tail = test_trips[:, 2]
    id2ent = data.id2ent
    id2rel = data.id2rel
    true_clusts_ent = data.true_clusts
    entid2clustid = data.entid2clustid
    ent_filter = data.label_filter
    bs = args.batch_size

    if args.use_cuda:
        ents = ents.cuda()
        rel_id = rel_id.cuda()

    # pdb.set_trace()
    test_scores = np.zeros((test_trips.shape[0], entTotal))
    n_batches = int(test_trips.shape[0] / bs) + 1
    for i in range(n_batches):
        ent = head[i * bs:min((i + 1) * bs, test_trips.shape[0])]
        r = rel[i * bs:min((i + 1) * bs, test_trips.shape[0])]

        samples, e_batch, e_len, r_batch, r_len = get_next_batch_test(ent, r, args, data)
        samples = Variable(torch.from_numpy(samples))
        if args.use_cuda:
            samples = samples.cuda()
        scores = model.get_embed_my(samples, ents, e_batch, e_len, r_batch, r_len)
        test_scores[i * bs:min((i + 1) * bs, test_trips.shape[0]), :] = scores.cpu().data.numpy()

    pipeline_dict, terminators_dict = load_model_all(args)

    # json_result={}
    max_num = args.N_each
    start_time = time.time()
    for j in range(test_trips.shape[0]):
    # for j in range(10):
        print("Evaluation Phase: sample {}/{} total samples".format(j + 1, test_trips.shape[0]), end="\r")
        sample_scores_nosort = -test_scores[j, :]

        # json_result[j] = []

        # pdb.set_trace()
        sample_scores = np.argsort(sample_scores_nosort)
        sample_scores_edit = sample_scores.copy()

        _filter = []
        if (head[j], rel[j]) in ent_filter: _filter = ent_filter[(head[j], rel[j])]


        if j % 2 == 1:
            # pdb.set_trace()
            tail_j_text = data.id2ent[head[j]]
            rel_j_text = data.id2rel[rel[j]][9:]

            H_t_clust_mention = set(true_clusts_ent[tail[j]])
            H_r_mention, H_h_mention = get_rank_mention(sample_scores, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention.append(H_r_mention)
            H_inv_Rank_mention.append(1 / H_r_mention)
            H_Hits_mention += H_h_mention

            if H_r_mention <= max_num:

                temp_sample_scores = sample_scores[:max_num]
                pred_score_embed = get_pred_score_embed(temp_sample_scores, sample_scores_nosort)
                prompt1, key_sample_scores1 = get_prompt_head1(temp_sample_scores, rel_j_text, tail_j_text, data)
                prompt2, key_sample_scores2 = get_prompt_head2(temp_sample_scores, rel_j_text, tail_j_text, data)

                pred_scores_list = []
                for LLMname_key in pipeline_dict:
                    pipeline = pipeline_dict[LLMname_key]
                    terminators = terminators_dict[LLMname_key]

                    pred_scores1, pred1 = after_prediction(args, data, key_sample_scores1, prompt1, max_num, LLMname_key, pipeline, terminators)
                    pred_scores2, pred2 = after_prediction(args, data, key_sample_scores2, prompt2, max_num, LLMname_key, pipeline, terminators)
                    pred_scores_list.append(pred_scores1)
                    pred_scores_list.append(pred_scores2)

                sample_scores_edit = multiple_pred(pred_score_embed, pred_scores_list, sample_scores, sample_scores_edit)

            H_r_mention_edit, H_h_mention_edit = get_rank_mention(sample_scores_edit, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention_edit.append(H_r_mention_edit)
            H_inv_Rank_mention_edit.append(1 / H_r_mention_edit)
            H_Hits_mention_edit += H_h_mention_edit

            # print("head: "+str(H_Rank_mention)+","+str(H_Rank_mention_edit)+"\n")


        else:
            head_j_text = data.id2ent[head[j]]
            rel_j_text = data.id2rel[rel[j]]

            T_t_clust_mention = set(true_clusts_ent[tail[j]])
            T_r_mention, T_h_mention = get_rank_mention(sample_scores, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention.append(T_r_mention)
            T_inv_Rank_mention.append(1 / T_r_mention)
            T_Hits_mention += T_h_mention

            # pdb.set_trace()
            if T_r_mention <= max_num:
                temp_sample_scores = sample_scores[:max_num]
                pred_score_embed = get_pred_score_embed(temp_sample_scores, sample_scores_nosort)
                prompt1, key_sample_scores1 = get_prompt_tail1(temp_sample_scores, rel_j_text, head_j_text, data)
                prompt2, key_sample_scores2 = get_prompt_tail2(temp_sample_scores, rel_j_text, head_j_text, data)

                pred_scores_list = []
                for LLMname_key in pipeline_dict:
                    pipeline = pipeline_dict[LLMname_key]
                    terminators = terminators_dict[LLMname_key]

                    pred_scores1, pred1 = after_prediction(args, data, key_sample_scores1, prompt1, max_num, LLMname_key, pipeline, terminators)
                    pred_scores2, pred2 = after_prediction(args, data, key_sample_scores2, prompt2, max_num, LLMname_key, pipeline, terminators)
                    pred_scores_list.append(pred_scores1)
                    pred_scores_list.append(pred_scores2)

                sample_scores_edit = multiple_pred(pred_score_embed, pred_scores_list, sample_scores, sample_scores_edit)


            T_r_mention_edit, T_h_mention_edit = get_rank_mention(sample_scores_edit, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention_edit.append(T_r_mention_edit)
            T_inv_Rank_mention_edit.append(1 / T_r_mention_edit)
            T_Hits_mention_edit += T_h_mention_edit

            # print("tail: " + str(T_Rank_mention) + "," + str(T_Rank_mention_edit) + "\n")


    end_time = time.time()
    with open(output_path + '/result_LLM.txt', 'a', encoding='utf-8') as f:
        f.write('***********************************************\n')
        f.write(str(np.mean(np.array(H_Rank_mention))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention[i] / len(H_Rank_mention)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention[i] / len(T_Rank_mention)) + '\t')
        f.write('\n')

        f.write(str(np.mean(np.array(H_Rank_mention_edit))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention_edit))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention_edit[i] / len(H_Rank_mention_edit)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention_edit))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention_edit))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention_edit[i] / len(T_Rank_mention_edit)) + '\t')
        f.write('\n')

        f.write('***********************************************\n')

    with open(output_path + '/predict_LLM_final_detail.txt', 'a', encoding='utf-8') as f:
        f.write("head\n" + str(H_Rank_mention) + "\n" + str(H_Rank_mention_edit) + "\n")
        f.write("tail\n" + str(T_Rank_mention) + "\n" + str(T_Rank_mention_edit) + "\n")
        f.write("time\n" + str(end_time-start_time))

    print("time="+str(end_time-start_time))
    # with open(output_path + '/json_result.json', 'w', encoding='utf-8') as f:
    #     json.dump(json_result, f)

def evaluate_final_withLLM_progressive(model, entTotal, num_rels, test_trips, args, data, output_path):
    ents = torch.arange(0, entTotal, dtype=torch.long)
    rel_id = torch.arange(0, num_rels, dtype=torch.long)

    H_Rank_mention = []
    H_inv_Rank_mention = []
    H_Hits_mention = np.zeros((len(args.Hits)))

    H_Rank_mention_edit = []
    H_inv_Rank_mention_edit = []
    H_Hits_mention_edit = np.zeros((len(args.Hits)))

    T_Rank_mention = []
    T_inv_Rank_mention = []
    T_Hits_mention = np.zeros((len(args.Hits)))

    T_Rank_mention_edit = []
    T_inv_Rank_mention_edit = []
    T_Hits_mention_edit = np.zeros((len(args.Hits)))

    head = test_trips[:, 0]
    rel = test_trips[:, 1]
    tail = test_trips[:, 2]
    id2ent = data.id2ent
    id2rel = data.id2rel
    true_clusts_ent = data.true_clusts
    entid2clustid = data.entid2clustid
    ent_filter = data.label_filter
    bs = args.batch_size

    if args.use_cuda:
        ents = ents.cuda()
        rel_id = rel_id.cuda()

    # pdb.set_trace()
    test_scores = np.zeros((test_trips.shape[0], entTotal))
    n_batches = int(test_trips.shape[0] / bs) + 1
    for i in range(n_batches):
        ent = head[i * bs:min((i + 1) * bs, test_trips.shape[0])]
        r = rel[i * bs:min((i + 1) * bs, test_trips.shape[0])]

        samples, e_batch, e_len, r_batch, r_len = get_next_batch_test(ent, r, args, data)
        samples = Variable(torch.from_numpy(samples))
        if args.use_cuda:
            samples = samples.cuda()
        scores = model.get_embed_my(samples, ents, e_batch, e_len, r_batch, r_len)
        test_scores[i * bs:min((i + 1) * bs, test_trips.shape[0]), :] = scores.cpu().data.numpy()

    start_time = time.time()
    if 'llama3' or 'qwen' or 'all' in args.LLMname:
        pipeline_dict, terminators_dict = load_model_all(args)
    else:
        pipeline_dict, terminators_dict = None, None

    M_all = args.M_all
    N_each = args.N_each
    factor = args.factor
    # json_result={}
    # for j in range(test_trips.shape[0]):
    for j in range(10):
        print("==========================================="+str(j))
        print("Evaluation Phase: sample {}/{} total samples".format(j + 1, test_trips.shape[0]), end="\r")
        sample_scores_nosort = -test_scores[j, :]

        # json_result[j] = []


        # pdb.set_trace()
        sample_scores = np.argsort(sample_scores_nosort)
        sample_scores_ori = sample_scores.copy()
        sample_scores_edit = sample_scores.copy()

        _filter = []
        if (head[j], rel[j]) in ent_filter: _filter = ent_filter[(head[j], rel[j])]


        if j % 2 == 1:
            # pdb.set_trace()
            tail_j_text = data.id2ent[head[j]]
            rel_j_text = data.id2rel[rel[j]][9:]

            H_t_clust_mention = set(true_clusts_ent[tail[j]])
            H_r_mention, H_h_mention = get_rank_mention(sample_scores_ori, H_t_clust_mention, args.Hits, entid2clustid,_filter)
            H_Rank_mention.append(H_r_mention)
            H_inv_Rank_mention.append(1 / H_r_mention)
            H_Hits_mention += H_h_mention

            if H_r_mention < M_all:
                # pdb.set_trace()
                # split the entity to groups with 10, max_num=100
                # for num_i in range(max_num):
                # temp_sample_scores = sample_scores[num_i * 10:(num_i + 1) * 10]
                # first round
                # print("----------------First round----------------")
                start_id = M_all - N_each
                while True:
                    print("**********************************"+str(start_id))
                    sample_scores_edit = LLM_predict_head(start_id, N_each, sample_scores, sample_scores_nosort, sample_scores_edit,
                                                          rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args)
                    sample_scores = sample_scores_edit.copy()
                    if start_id == 0:
                        break
                    start_id = start_id - int(N_each * factor)
                    if start_id < 0:
                        start_id = 0



                # start_id = 15
                # sample_scores_edit = LLM_predict_head(start_id, max_num, sample_scores, sample_scores_nosort, sample_scores_edit,
                #                                       rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args)
                # sample_scores = sample_scores_edit.copy()
                # start_id = 10
                # sample_scores_edit = LLM_predict_head(start_id, max_num, sample_scores, sample_scores_nosort, sample_scores_edit,
                #                                       rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args)
                # sample_scores = sample_scores_edit.copy()
                # start_id = 5
                # sample_scores_edit = LLM_predict_head(start_id, max_num, sample_scores, sample_scores_nosort, sample_scores_edit,
                #                                       rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args)
                # sample_scores = sample_scores_edit.copy()
                # start_id = 0
                # sample_scores_edit = LLM_predict_head(start_id, max_num, sample_scores, sample_scores_nosort, sample_scores_edit,
                #                                  rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args)
                # print("H_r_mention=" + str(H_r_mention))


            # pdb.set_trace()
            H_r_mention_edit, H_h_mention_edit = get_rank_mention(sample_scores_edit, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention_edit.append(H_r_mention_edit)
            H_inv_Rank_mention_edit.append(1 / H_r_mention_edit)
            H_Hits_mention_edit += H_h_mention_edit

            print("head: "+str(H_Rank_mention)+","+str(H_Rank_mention_edit)+"\n")

        else:
            head_j_text = data.id2ent[head[j]]
            rel_j_text = data.id2rel[rel[j]]

            T_t_clust_mention = set(true_clusts_ent[tail[j]])
            T_r_mention, T_h_mention = get_rank_mention(sample_scores_ori, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention.append(T_r_mention)
            T_inv_Rank_mention.append(1 / T_r_mention)
            T_Hits_mention += T_h_mention


            if T_r_mention < M_all:
                start_id = M_all - N_each
                while True:
                    print("**********************************" + str(start_id))
                    sample_scores_edit = LLM_predict_tail(start_id, N_each, sample_scores, sample_scores_nosort,
                                                          sample_scores_edit, rel_j_text,
                                                          head_j_text, data, pipeline_dict, terminators_dict, args)
                    sample_scores = sample_scores_edit.copy()
                    if start_id == 0:
                        break
                    start_id = start_id - int(N_each * factor)
                    if start_id < 0:
                        start_id = 0


                # start_id = 15
                # sample_scores_edit = LLM_predict_tail(start_id, max_num, sample_scores, sample_scores_nosort,
                #                                       sample_scores_edit, rel_j_text,
                #                                       head_j_text, data, pipeline_dict, terminators_dict, args)
                # sample_scores = sample_scores_edit.copy()
                # start_id = 10
                # sample_scores_edit = LLM_predict_tail(start_id, max_num, sample_scores, sample_scores_nosort,
                #                                       sample_scores_edit, rel_j_text,
                #                                       head_j_text, data, pipeline_dict, terminators_dict, args)
                # sample_scores = sample_scores_edit.copy()
                # start_id = 5
                # sample_scores_edit = LLM_predict_tail(start_id, max_num, sample_scores, sample_scores_nosort,
                #                                       sample_scores_edit, rel_j_text,
                #                                       head_j_text, data, pipeline_dict, terminators_dict, args)
                # sample_scores = sample_scores_edit.copy()
                # start_id = 0
                # sample_scores_edit = LLM_predict_tail(start_id, max_num, sample_scores, sample_scores_nosort,
                #                                       sample_scores_edit, rel_j_text,
                #                                       head_j_text, data, pipeline_dict, terminators_dict, args)
                # print("T_r_mention="+str(T_r_mention))

            # pdb.set_trace()
            T_r_mention_edit, T_h_mention_edit = get_rank_mention(sample_scores_edit, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention_edit.append(T_r_mention_edit)
            T_inv_Rank_mention_edit.append(1 / T_r_mention_edit)
            T_Hits_mention_edit += T_h_mention_edit

            print("tail: " + str(T_Rank_mention) + "," + str(T_Rank_mention_edit) + "\n")

    end_time = time.time()
    print(end_time - start_time)
    return

    with open(output_path + '/result_LLM.txt', 'a', encoding='utf-8') as f:
        f.write('***********************************************\n')
        f.write(str(np.mean(np.array(H_Rank_mention))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention[i] / len(H_Rank_mention)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention[i] / len(T_Rank_mention)) + '\t')
        f.write('\n')

        f.write(str(np.mean(np.array(H_Rank_mention_edit))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention_edit))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention_edit[i] / len(H_Rank_mention_edit)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention_edit))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention_edit))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention_edit[i] / len(T_Rank_mention_edit)) + '\t')
        f.write('\n')

        f.write('***********************************************\n')

    with open(output_path + '/predict_LLM_final_detail.txt', 'a', encoding='utf-8') as f:
        f.write("head\n" + str(H_Rank_mention) + "\n" + str(H_Rank_mention_edit) + "\n")
        f.write("tail\n" + str(T_Rank_mention) + "\n" + str(T_Rank_mention_edit) + "\n")

    # with open(output_path + '/json_result.json', 'w', encoding='utf-8') as f:
    #     json.dump(json_result, f)


def evaluate_final_withLLM_cross(model, entTotal, num_rels, test_trips, args, data, output_path):
    ents = torch.arange(0, entTotal, dtype=torch.long)
    rel_id = torch.arange(0, num_rels, dtype=torch.long)

    H_Rank_mention = []
    H_inv_Rank_mention = []
    H_Hits_mention = np.zeros((len(args.Hits)))

    H_Rank_mention_edit = []
    H_inv_Rank_mention_edit = []
    H_Hits_mention_edit = np.zeros((len(args.Hits)))

    T_Rank_mention = []
    T_inv_Rank_mention = []
    T_Hits_mention = np.zeros((len(args.Hits)))

    T_Rank_mention_edit = []
    T_inv_Rank_mention_edit = []
    T_Hits_mention_edit = np.zeros((len(args.Hits)))

    head = test_trips[:, 0]
    rel = test_trips[:, 1]
    tail = test_trips[:, 2]
    id2ent = data.id2ent
    id2rel = data.id2rel
    true_clusts_ent = data.true_clusts
    entid2clustid = data.entid2clustid
    ent_filter = data.label_filter
    bs = args.batch_size

    if args.use_cuda:
        ents = ents.cuda()
        rel_id = rel_id.cuda()

    # pdb.set_trace()
    test_scores = np.zeros((test_trips.shape[0], entTotal))
    n_batches = int(test_trips.shape[0] / bs) + 1
    for i in range(n_batches):
        ent = head[i * bs:min((i + 1) * bs, test_trips.shape[0])]
        r = rel[i * bs:min((i + 1) * bs, test_trips.shape[0])]

        samples, e_batch, e_len, r_batch, r_len = get_next_batch_test(ent, r, args, data)
        samples = Variable(torch.from_numpy(samples))
        if args.use_cuda:
            samples = samples.cuda()
        scores = model.get_embed_my(samples, ents, e_batch, e_len, r_batch, r_len)
        test_scores[i * bs:min((i + 1) * bs, test_trips.shape[0]), :] = scores.cpu().data.numpy()

    start_time = time.time()
    if 'llama3' or 'qwen' or 'all' in args.LLMname:
        pipeline_dict, terminators_dict = load_model_all(args)
    else:
        pipeline_dict, terminators_dict = None, None

    # json_result={}
    # for j in range(test_trips.shape[0]):
    for j in range(10):
        print("===========================================" + str(j))
        print("Evaluation Phase: sample {}/{} total samples".format(j + 1, test_trips.shape[0]), end="\r")
        sample_scores_nosort = -test_scores[j, :]

        # json_result[j] = []

        # pdb.set_trace()
        sample_scores = np.argsort(sample_scores_nosort)
        sample_scores_ori = sample_scores.copy()
        sample_scores_edit = sample_scores.copy()

        _filter = []
        if (head[j], rel[j]) in ent_filter: _filter = ent_filter[(head[j], rel[j])]

        max_num = 10
        if j % 2 == 1:
            # pdb.set_trace()
            tail_j_text = data.id2ent[head[j]]
            rel_j_text = data.id2rel[rel[j]][9:]

            H_t_clust_mention = set(true_clusts_ent[tail[j]])
            H_r_mention, H_h_mention = get_rank_mention(sample_scores_ori, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention.append(H_r_mention)
            H_inv_Rank_mention.append(1 / H_r_mention)
            H_Hits_mention += H_h_mention

            # pdb.set_trace()
            # split the entity to groups with 10, max_num=100
            # for num_i in range(max_num):
            # temp_sample_scores = sample_scores[num_i * 10:(num_i + 1) * 10]
            if H_r_mention < args.M_all:
                # first round
                print("----------------First round----------------")
                start_id = 0
                sample_scores_edit = LLM_predict_head(start_id, max_num, sample_scores, sample_scores_nosort, sample_scores_edit,
                                                 rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args)
                start_id = 10
                sample_scores_edit = LLM_predict_head(start_id, max_num, sample_scores, sample_scores_nosort, sample_scores_edit,
                                                   rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args)
                start_id = 20
                sample_scores_edit = LLM_predict_head(start_id, max_num, sample_scores, sample_scores_nosort, sample_scores_edit,
                                                    rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args)
                print("----------------Second round----------------")
                # second round
                sample_scores=sample_scores_edit.copy()
                start_id = 5
                sample_scores_edit = LLM_predict_head(start_id, max_num, sample_scores, sample_scores_nosort, sample_scores_edit,
                                                 rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args)
                start_id = 15
                sample_scores_edit = LLM_predict_head(start_id, max_num, sample_scores, sample_scores_nosort, sample_scores_edit,
                                                 rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args)
                # Third round
                print("----------------Third round----------------")
                sample_scores = sample_scores_edit.copy()
                start_id = 0
                sample_scores_edit = LLM_predict_head(start_id, max_num, sample_scores, sample_scores_nosort, sample_scores_edit,
                                                 rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args)
                start_id = 10
                sample_scores_edit = LLM_predict_head(start_id, max_num, sample_scores, sample_scores_nosort, sample_scores_edit,
                                                 rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args)
                start_id = 20
                sample_scores_edit = LLM_predict_head(start_id, max_num, sample_scores, sample_scores_nosort, sample_scores_edit,
                                                 rel_j_text, tail_j_text, data, pipeline_dict, terminators_dict, args)

            H_r_mention_edit, H_h_mention_edit = get_rank_mention(sample_scores_edit, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention_edit.append(H_r_mention_edit)
            H_inv_Rank_mention_edit.append(1 / H_r_mention_edit)
            H_Hits_mention_edit += H_h_mention_edit

            # print("head: "+str(H_Rank_mention)+","+str(H_Rank_mention_edit)+"\n")

            # with open(output_path + '/predict_LLM_head.txt', 'a', encoding='utf-8') as f:
            #     f.write(str(j)+"\t")
            #     f.write(str(pred1) + '\t')
            #     f.write(str(pred2) + '\t')
            #     # f.write(str(pred3) + '\t')
            #     if H_r_mention_edit<H_r_mention:
            #         f.write(str(H_r_mention) + "\t" + str(H_r_mention_edit) + "\tTrue\n")
            #     else:
            #         f.write(str(H_r_mention) + "\t" + str(H_r_mention_edit) + "\tFalse\n")

        else:
            head_j_text = data.id2ent[head[j]]
            rel_j_text = data.id2rel[rel[j]]

            T_t_clust_mention = set(true_clusts_ent[tail[j]])
            T_r_mention, T_h_mention = get_rank_mention(sample_scores_ori, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention.append(T_r_mention)
            T_inv_Rank_mention.append(1 / T_r_mention)
            T_Hits_mention += T_h_mention

            # pdb.set_trace()
            if T_r_mention < args.M_all:
                # first round
                print("----------------First round----------------")
                start_id = 0
                sample_scores_edit = LLM_predict_tail(start_id, max_num, sample_scores, sample_scores_nosort,
                                                      sample_scores_edit, rel_j_text,
                                                      head_j_text, data, pipeline_dict, terminators_dict, args)
                start_id = 10
                sample_scores_edit = LLM_predict_tail(start_id, max_num, sample_scores, sample_scores_nosort,
                                                      sample_scores_edit, rel_j_text,
                                                      head_j_text, data, pipeline_dict, terminators_dict, args)
                start_id = 20
                sample_scores_edit = LLM_predict_tail(start_id, max_num, sample_scores, sample_scores_nosort,
                                                      sample_scores_edit, rel_j_text,
                                                      head_j_text, data, pipeline_dict, terminators_dict, args)
                # second round
                print("----------------Second round----------------")
                sample_scores = sample_scores_edit.copy()
                start_id = 5
                sample_scores_edit = LLM_predict_tail(start_id, max_num, sample_scores, sample_scores_nosort,
                                                      sample_scores_edit, rel_j_text,
                                                      head_j_text, data, pipeline_dict, terminators_dict, args)
                start_id = 15
                sample_scores_edit = LLM_predict_tail(start_id, max_num, sample_scores, sample_scores_nosort,
                                                      sample_scores_edit, rel_j_text,
                                                      head_j_text, data, pipeline_dict, terminators_dict, args)
                # third round
                print("----------------Third round----------------")
                sample_scores = sample_scores_edit.copy()
                start_id = 0
                sample_scores_edit = LLM_predict_tail(start_id, max_num, sample_scores, sample_scores_nosort,
                                                      sample_scores_edit, rel_j_text,
                                                      head_j_text, data, pipeline_dict, terminators_dict, args)
                start_id = 10
                sample_scores_edit = LLM_predict_tail(start_id, max_num, sample_scores, sample_scores_nosort,
                                                      sample_scores_edit, rel_j_text,
                                                      head_j_text, data, pipeline_dict, terminators_dict, args)
                start_id = 20
                sample_scores_edit = LLM_predict_tail(start_id, max_num, sample_scores, sample_scores_nosort,
                                                      sample_scores_edit, rel_j_text,
                                                      head_j_text, data, pipeline_dict, terminators_dict, args)

            # pdb.set_trace()
            T_r_mention_edit, T_h_mention_edit = get_rank_mention(sample_scores_edit, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention_edit.append(T_r_mention_edit)
            T_inv_Rank_mention_edit.append(1 / T_r_mention_edit)
            T_Hits_mention_edit += T_h_mention_edit

            # print("tail: " + str(T_Rank_mention) + "," + str(T_Rank_mention_edit) + "\n")

            # with open(output_path + '/predict_LLM_tail.txt', 'a', encoding='utf-8') as f:
            #     f.write(str(j)+"\t")
            #     f.write(str(pred1) + '\t')
            #     f.write(str(pred2) + '\t')
            #     # f.write(str(pred3) + '\t')
            #     if T_r_mention_edit<T_r_mention:
            #         f.write(str(T_r_mention) + "\t" + str(T_r_mention_edit) + "\tTrue\n")
            #     else:
            #         f.write(str(T_r_mention) + "\t" + str(T_r_mention_edit) + "\tFalse\n")

    end_time = time.time()
    print(end_time-start_time)
    return

    with open(output_path + '/result_LLM.txt', 'a', encoding='utf-8') as f:
        f.write('***********************************************\n')
        f.write(str(np.mean(np.array(H_Rank_mention))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention[i] / len(H_Rank_mention)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention[i] / len(T_Rank_mention)) + '\t')
        f.write('\n')

        f.write(str(np.mean(np.array(H_Rank_mention_edit))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention_edit))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention_edit[i] / len(H_Rank_mention_edit)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention_edit))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention_edit))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention_edit[i] / len(T_Rank_mention_edit)) + '\t')
        f.write('\n')

        f.write('***********************************************\n')

    with open(output_path + '/predict_LLM_final_detail.txt', 'a', encoding='utf-8') as f:
        f.write("head\n" + str(H_Rank_mention) + "\n" + str(H_Rank_mention_edit) + "\n")
        f.write("tail\n" + str(T_Rank_mention) + "\n" + str(T_Rank_mention_edit) + "\n")

    # with open(output_path + '/json_result.json', 'w', encoding='utf-8') as f:
    #     json.dump(json_result, f)






def evaluate_final_withLLM_2turns(model, entTotal, num_rels, test_trips, args, data):
    ents = torch.arange(0, entTotal, dtype=torch.long)
    rel_id = torch.arange(0, num_rels, dtype=torch.long)

    H_Rank_mention = []
    H_inv_Rank_mention = []
    H_Hits_mention = np.zeros((len(args.Hits)))

    H_Rank_mention_edit_20 = []
    H_inv_Rank_mention_edit_20 = []
    H_Hits_mention_edit_20 = np.zeros((len(args.Hits)))

    H_Rank_mention_edit_10 = []
    H_inv_Rank_mention_edit_10 = []
    H_Hits_mention_edit_10 = np.zeros((len(args.Hits)))

    T_Rank_mention = []
    T_inv_Rank_mention = []
    T_Hits_mention = np.zeros((len(args.Hits)))

    T_Rank_mention_edit_20 = []
    T_inv_Rank_mention_edit_20 = []
    T_Hits_mention_edit_20 = np.zeros((len(args.Hits)))

    T_Rank_mention_edit_10 = []
    T_inv_Rank_mention_edit_10 = []
    T_Hits_mention_edit_10 = np.zeros((len(args.Hits)))





    head = test_trips[:, 0]
    rel = test_trips[:, 1]
    tail = test_trips[:, 2]
    id2ent = data.id2ent
    id2rel = data.id2rel
    true_clusts_ent = data.true_clusts
    entid2clustid = data.entid2clustid
    ent_filter = data.label_filter
    bs = args.batch_size

    if args.use_cuda:
        ents = ents.cuda()
        rel_id = rel_id.cuda()

    # pdb.set_trace()
    test_scores = np.zeros((test_trips.shape[0], entTotal))
    n_batches = int(test_trips.shape[0] / bs) + 1
    for i in range(n_batches):
        ent = head[i * bs:min((i + 1) * bs, test_trips.shape[0])]
        r = rel[i * bs:min((i + 1) * bs, test_trips.shape[0])]

        samples, e_batch, e_len, r_batch, r_len = get_next_batch_test(ent, r, args, data)
        samples = Variable(torch.from_numpy(samples))
        if args.use_cuda:
            samples = samples.cuda()
        scores = model.get_embed_my(samples, ents, e_batch, e_len, r_batch, r_len)
        test_scores[i * bs:min((i + 1) * bs, test_trips.shape[0]), :] = scores.cpu().data.numpy()

    if 'llama3' in args.LLMname:
        pipeline, terminators = load_model(args)
    else:
        pipeline, terminators = None, None

    json_result_20={}
    json_result_10 = {}
    for j in range(test_trips.shape[0]):
    # for j in range(10):
        print("Evaluation Phase: sample {}/{} total samples".format(j + 1, test_trips.shape[0]), end="\r")
        sample_scores_nosort = -test_scores[j, :]

        json_result_20[j] = []
        json_result_10[j] = []

        # pdb.set_trace()
        sample_scores = np.argsort(sample_scores_nosort)
        sample_scores_edit_20 = sample_scores.copy()
        sample_scores_edit_10 = sample_scores.copy()

        _filter = []
        if (head[j], rel[j]) in ent_filter: _filter = ent_filter[(head[j], rel[j])]

        # max_num = 2
        if j % 2 == 1:
            # pdb.set_trace()
            tail_j_text = data.id2ent[head[j]]
            rel_j_text = data.id2rel[rel[j]][9:]

            # pdb.set_trace()
            # split the entity to groups with 10, max_num=100
            # for num_i in range(max_num):
            # temp_sample_scores = sample_scores[num_i * 10:(num_i + 1) * 10]

            # temp_sample_scores = sample_scores[:max_num*10]
            #
            # pred_score_embed = get_pred_score_embed(temp_sample_scores, sample_scores_nosort)
            #
            # prompt1, key_sample_scores1 = get_prompt_head1(temp_sample_scores, rel_j_text, tail_j_text, data)
            # pred_scores1, pred1 = after_prediction(args, data, key_sample_scores1, prompt1, max_num, pipeline, terminators)
            #
            # prompt2, key_sample_scores2 = get_prompt_head2(temp_sample_scores, rel_j_text, tail_j_text, data)
            # pred_scores2, pred2 = after_prediction(args, data, key_sample_scores2, prompt2, max_num, pipeline, terminators)
            #
            # prompt3, key_sample_scores3 = get_prompt_head3(temp_sample_scores, rel_j_text, tail_j_text, data)
            # pred_scores3, pred3 = after_prediction3(args, data, key_sample_scores3, prompt3, max_num, pipeline, terminators)
            #
            # sample_scores_edit = multiple_pred(pred_score_embed, pred_scores1, pred_scores2, pred_scores3, sample_scores, sample_scores_edit)
            # # pdb.set_trace()
            # json_result[j].append(pred_score_embed.tolist())
            # json_result[j].append(pred_scores1)
            # json_result[j].append(pred_scores2)
            # json_result[j].append(pred_scores3)

            sample_scores_edit_20, json_result_20 = get_LLM_scores_head(j, sample_scores, sample_scores_edit_20, sample_scores_nosort, rel_j_text, tail_j_text, json_result_20, args, data, pipeline, terminators, max_num=2)
            sample_scores_edit_10, json_result_10 = get_LLM_scores_head(j, sample_scores_edit_20, sample_scores_edit_10, sample_scores_nosort, rel_j_text, tail_j_text, json_result_10, args, data, pipeline, terminators, max_num=1)

            # pdb.set_trace()
            H_t_clust_mention = set(true_clusts_ent[tail[j]])

            H_r_mention, H_h_mention = get_rank_mention(sample_scores, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention.append(H_r_mention)
            H_inv_Rank_mention.append(1 / H_r_mention)
            H_Hits_mention += H_h_mention

            H_r_mention_edit_20, H_h_mention_edit_20 = get_rank_mention(sample_scores_edit_20, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention_edit_20.append(H_r_mention_edit_20)
            H_inv_Rank_mention_edit_20.append(1 / H_r_mention_edit_20)
            H_Hits_mention_edit_20 += H_h_mention_edit_20

            H_r_mention_edit_10, H_h_mention_edit_10 = get_rank_mention(sample_scores_edit_10, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention_edit_10.append(H_r_mention_edit_10)
            H_inv_Rank_mention_edit_10.append(1 / H_r_mention_edit_10)
            H_Hits_mention_edit_10 += H_h_mention_edit_10

            print("head: "+str(H_Rank_mention)+","+str(H_Rank_mention_edit_20)+","+str(H_Rank_mention_edit_10)+"\n")

            # with open('output/' + args.dataset + '/predict_LLM_head.txt', 'a', encoding='utf-8') as f:
            #     f.write(str(j)+"\t")
            #     f.write(str(pred1) + '\t')
            #     f.write(str(pred2) + '\t')
            #     f.write(str(pred3) + '\t')
            #     if H_r_mention_edit<H_r_mention:
            #         f.write(str(H_r_mention) + "\t" + str(H_r_mention_edit) + "\tTrue\n")
            #     else:
            #         f.write(str(H_r_mention) + "\t" + str(H_r_mention_edit) + "\tFalse\n")

        else:
            head_j_text = data.id2ent[head[j]]
            rel_j_text = data.id2rel[rel[j]]

            # pdb.set_trace()
            # temp_sample_scores = sample_scores[:max_num*10]
            #
            # pred_score_embed = get_pred_score_embed(temp_sample_scores, sample_scores_nosort)
            #
            # prompt1, key_sample_scores1 = get_prompt_tail1(temp_sample_scores, rel_j_text, head_j_text, data)
            # pred_scores1, pred1 = after_prediction(args, data, key_sample_scores1, prompt1, max_num, pipeline, terminators)
            #
            # prompt2, key_sample_scores2 = get_prompt_tail2(temp_sample_scores, rel_j_text, head_j_text, data)
            # pred_scores2, pred2 = after_prediction(args, data, key_sample_scores2, prompt2, max_num, pipeline, terminators)
            #
            # prompt3, key_sample_scores3 = get_prompt_tail3(temp_sample_scores, rel_j_text, head_j_text, data)
            # pred_scores3, pred3 = after_prediction3(args, data, key_sample_scores3, prompt3, max_num, pipeline, terminators)
            #
            # sample_scores_edit = multiple_pred(pred_score_embed, pred_scores1, pred_scores2, pred_scores3, sample_scores, sample_scores_edit)
            # json_result[j].append(pred_score_embed.tolist())
            # json_result[j].append(pred_scores1)
            # json_result[j].append(pred_scores2)
            # json_result[j].append(pred_scores3)

            sample_scores_edit_20, json_result_20 = get_LLM_scores_tail(j, sample_scores, sample_scores_edit_20, sample_scores_nosort, rel_j_text, head_j_text, json_result_20, args, data, pipeline, terminators, max_num=2)
            sample_scores_edit_10, json_result_10 = get_LLM_scores_tail(j, sample_scores_edit_20, sample_scores_edit_10, sample_scores_nosort, rel_j_text, head_j_text, json_result_10, args, data, pipeline, terminators, max_num=1)


            # pdb.set_trace()
            T_t_clust_mention = set(true_clusts_ent[tail[j]])

            T_r_mention, T_h_mention = get_rank_mention(sample_scores, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention.append(T_r_mention)
            T_inv_Rank_mention.append(1 / T_r_mention)
            T_Hits_mention += T_h_mention

            T_r_mention_edit_20, T_h_mention_edit_20 = get_rank_mention(sample_scores_edit_20, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention_edit_20.append(T_r_mention_edit_20)
            T_inv_Rank_mention_edit_20.append(1 / T_r_mention_edit_20)
            T_Hits_mention_edit_20 += T_h_mention_edit_20

            T_r_mention_edit_10, T_h_mention_edit_10 = get_rank_mention(sample_scores_edit_10, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention_edit_10.append(T_r_mention_edit_10)
            T_inv_Rank_mention_edit_10.append(1 / T_r_mention_edit_10)
            T_Hits_mention_edit_10 += T_h_mention_edit_10

            print("tail: " + str(T_Rank_mention) + "," + str(T_Rank_mention_edit_20) + "," + str(T_Rank_mention_edit_10) + "\n")

            # with open('output/' + args.dataset + '/predict_LLM_tail.txt', 'a', encoding='utf-8') as f:
            #     f.write(str(j)+"\t")
            #     f.write(str(pred1) + '\t')
            #     f.write(str(pred2) + '\t')
            #     f.write(str(pred3) + '\t')
            #     if T_r_mention_edit<T_r_mention:
            #         f.write(str(T_r_mention) + "\t" + str(T_r_mention_edit) + "\tTrue\n")
            #     else:
            #         f.write(str(T_r_mention) + "\t" + str(T_r_mention_edit) + "\tFalse\n")


    with open('output/' + args.dataset + '/result_LLM.txt', 'a', encoding='utf-8') as f:
        f.write('***********************************************\n')
        f.write(str(np.mean(np.array(H_Rank_mention))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention[i] / len(H_Rank_mention)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention[i] / len(T_Rank_mention)) + '\t')
        f.write('\n')

        f.write(str(np.mean(np.array(H_Rank_mention_edit_20))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention_edit_20))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention_edit_20[i] / len(H_Rank_mention_edit_20)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention_edit_20))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention_edit_20))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention_edit_20[i] / len(T_Rank_mention_edit_20)) + '\t')
        f.write('\n')

        f.write(str(np.mean(np.array(H_Rank_mention_edit_10))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention_edit_10))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention_edit_10[i] / len(H_Rank_mention_edit_10)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention_edit_10))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention_edit_10))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention_edit_10[i] / len(T_Rank_mention_edit_10)) + '\t')
        f.write('\n')

        f.write('***********************************************\n')

    with open('output/' + args.dataset + '/predict_LLM_final_detail.txt', 'a', encoding='utf-8') as f:
        f.write("head\n" + str(H_Rank_mention) + "\n" + str(H_Rank_mention_edit_20) + "\n" + str(H_Rank_mention_edit_10) + "\n")
        f.write("tail\n" + str(T_Rank_mention) + "\n" + str(T_Rank_mention_edit_10) + "\n" + str(T_Rank_mention_edit_10) + "\n")

    with open('output/' + args.dataset + '/json_result_20.json', 'w', encoding='utf-8') as f:
        json.dump(json_result_20, f)
    with open('output/' + args.dataset + '/json_result_10.json', 'w', encoding='utf-8') as f:
        json.dump(json_result_10, f)







def evaluate_final_withLLM_onlyresult(model, entTotal, num_rels, test_trips, args, data):
    ents = torch.arange(0, entTotal, dtype=torch.long)
    rel_id = torch.arange(0, num_rels, dtype=torch.long)

    H_Rank_mention = []
    H_inv_Rank_mention = []
    H_Hits_mention = np.zeros((len(args.Hits)))

    H_Rank_mention_edit = []
    H_inv_Rank_mention_edit = []
    H_Hits_mention_edit = np.zeros((len(args.Hits)))

    T_Rank_mention = []
    T_inv_Rank_mention = []
    T_Hits_mention = np.zeros((len(args.Hits)))

    T_Rank_mention_edit = []
    T_inv_Rank_mention_edit = []
    T_Hits_mention_edit = np.zeros((len(args.Hits)))

    head = test_trips[:, 0]
    rel = test_trips[:, 1]
    tail = test_trips[:, 2]
    id2ent = data.id2ent
    id2rel = data.id2rel
    true_clusts_ent = data.true_clusts
    entid2clustid = data.entid2clustid
    ent_filter = data.label_filter
    bs = args.batch_size

    if args.use_cuda:
        ents = ents.cuda()
        rel_id = rel_id.cuda()

    # pdb.set_trace()
    test_scores = np.zeros((test_trips.shape[0], entTotal))
    n_batches = int(test_trips.shape[0] / bs) + 1
    for i in range(n_batches):
        ent = head[i * bs:min((i + 1) * bs, test_trips.shape[0])]
        r = rel[i * bs:min((i + 1) * bs, test_trips.shape[0])]

        samples, e_batch, e_len, r_batch, r_len = get_next_batch_test(ent, r, args, data)
        samples = Variable(torch.from_numpy(samples))
        if args.use_cuda:
            samples = samples.cuda()
        scores = model.get_embed_my(samples, ents, e_batch, e_len, r_batch, r_len)
        test_scores[i * bs:min((i + 1) * bs, test_trips.shape[0]), :] = scores.cpu().data.numpy()

    # if 'llama3' in args.LLMname:
    #     pipeline, terminators = load_model(args)
    # else:
    #     pipeline, terminators = None, None

    with open('output/' + args.dataset + '/json_result.json', 'r') as f:
        # pdb.set_trace()
        json_result = json.load(f)

    for j in range(test_trips.shape[0]):
    # for j in range(10):
        print("Evaluation Phase: sample {}/{} total samples".format(j + 1, test_trips.shape[0]), end="\r")
        sample_scores_nosort = -test_scores[j, :]

        # json_result[j] = []
        # pdb.set_trace()
        sample_scores = np.argsort(sample_scores_nosort)
        sample_scores_edit = sample_scores.copy()

        json_result_j = json_result[str(j)]

        _filter = []
        if (head[j], rel[j]) in ent_filter: _filter = ent_filter[(head[j], rel[j])]

        max_num = 1
        if j % 2 == 1:
            # pdb.set_trace()
            tail_j_text = data.id2ent[head[j]]
            rel_j_text = data.id2rel[rel[j]][9:]

            # pdb.set_trace()
            # split the entity to groups with 10, max_num=100
            pred_scores=[]
            # for num_i in range(max_num):
            # temp_sample_scores = sample_scores[num_i * 10:(num_i + 1) * 10]
            temp_sample_scores = sample_scores[:max_num*10]

            # pred_score_embed = get_pred_score_embed(temp_sample_scores, sample_scores_nosort)
            #
            # prompt1, key_sample_scores1 = get_prompt_head1(temp_sample_scores, rel_j_text, tail_j_text, data)
            # pred_scores1, pred1 = after_prediction(args, data, key_sample_scores1, prompt1, max_num, pipeline, terminators)
            #
            # prompt2, key_sample_scores2 = get_prompt_head2(temp_sample_scores, rel_j_text, tail_j_text, data)
            # pred_scores2, pred2 = after_prediction(args, data, key_sample_scores2, prompt2, max_num, pipeline, terminators)
            #
            # prompt3, key_sample_scores3 = get_prompt_head3(temp_sample_scores, rel_j_text, tail_j_text, data)
            # pred_scores3, pred3 = after_prediction3(args, data, key_sample_scores3, prompt3, max_num, pipeline, terminators)
            pred_score_embed = json_result_j[0]
            pred_scores1 = json_result_j[1]
            pred_scores2 = json_result_j[2]
            pred_scores3 = json_result_j[3]
            sample_scores_edit = multiple_pred(pred_score_embed, pred_scores1, pred_scores2, pred_scores3, sample_scores, sample_scores_edit)

            # pdb.set_trace()
            H_t_clust_mention = set(true_clusts_ent[tail[j]])

            H_r_mention, H_h_mention = get_rank_mention(sample_scores, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention.append(H_r_mention)
            H_inv_Rank_mention.append(1 / H_r_mention)
            H_Hits_mention += H_h_mention

            H_r_mention_edit, H_h_mention_edit = get_rank_mention(sample_scores_edit, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention_edit.append(H_r_mention_edit)
            H_inv_Rank_mention_edit.append(1 / H_r_mention_edit)
            H_Hits_mention_edit += H_h_mention_edit

            print("head: "+str(H_Rank_mention)+","+str(H_Rank_mention_edit)+"\n")

        else:
            head_j_text = data.id2ent[head[j]]
            rel_j_text = data.id2rel[rel[j]]

            # pdb.set_trace()
            pred_scores=[]
            temp_sample_scores = sample_scores[:max_num*10]

            # pred_score_embed = get_pred_score_embed(temp_sample_scores, sample_scores_nosort)
            #
            # prompt1, key_sample_scores1 = get_prompt_tail1(temp_sample_scores, rel_j_text, head_j_text, data)
            # pred_scores1, pred1 = after_prediction(args, data, key_sample_scores1, prompt1, max_num, pipeline, terminators)
            #
            # prompt2, key_sample_scores2 = get_prompt_tail2(temp_sample_scores, rel_j_text, head_j_text, data)
            # pred_scores2, pred2 = after_prediction(args, data, key_sample_scores2, prompt2, max_num, pipeline, terminators)
            #
            # prompt3, key_sample_scores3 = get_prompt_tail3(temp_sample_scores, rel_j_text, head_j_text, data)
            # pred_scores3, pred3 = after_prediction3(args, data, key_sample_scores3, prompt3, max_num, pipeline, terminators)

            pred_score_embed = json_result_j[0]
            pred_scores1 = json_result_j[1]
            pred_scores2 = json_result_j[2]
            pred_scores3 = json_result_j[3]
            sample_scores_edit = multiple_pred(pred_score_embed, pred_scores1, pred_scores2, pred_scores3, sample_scores, sample_scores_edit)


            # pdb.set_trace()
            T_t_clust_mention = set(true_clusts_ent[tail[j]])

            T_r_mention, T_h_mention = get_rank_mention(sample_scores, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention.append(T_r_mention)
            T_inv_Rank_mention.append(1 / T_r_mention)
            T_Hits_mention += T_h_mention

            T_r_mention_edit, T_h_mention_edit = get_rank_mention(sample_scores_edit, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention_edit.append(T_r_mention_edit)
            T_inv_Rank_mention_edit.append(1 / T_r_mention_edit)
            T_Hits_mention_edit += T_h_mention_edit

            print("tail: " + str(T_Rank_mention) + "," + str(T_Rank_mention_edit) + "\n")



    with open('output/' + args.dataset + '/result_LLM.txt', 'a', encoding='utf-8') as f:
        f.write('***********************************************\n')
        f.write(str(np.mean(np.array(H_Rank_mention))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention[i] / len(H_Rank_mention)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention[i] / len(T_Rank_mention)) + '\t')
        f.write('\n')

        f.write(str(np.mean(np.array(H_Rank_mention_edit))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention_edit))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention_edit[i] / len(H_Rank_mention_edit)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention_edit))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention_edit))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention_edit[i] / len(T_Rank_mention_edit)) + '\t')
        f.write('\n')

        f.write('***********************************************\n')



def evaluate_final_withLLM_onlyresult2turns(model, entTotal, num_rels, test_trips, args, data):
    ents = torch.arange(0, entTotal, dtype=torch.long)
    rel_id = torch.arange(0, num_rels, dtype=torch.long)

    H_Rank_mention = []
    H_inv_Rank_mention = []
    H_Hits_mention = np.zeros((len(args.Hits)))

    H_Rank_mention_edit_20 = []
    H_inv_Rank_mention_edit_20 = []
    H_Hits_mention_edit_20 = np.zeros((len(args.Hits)))

    H_Rank_mention_edit_10 = []
    H_inv_Rank_mention_edit_10 = []
    H_Hits_mention_edit_10 = np.zeros((len(args.Hits)))

    H_Rank_mention_edit_5 = []
    H_inv_Rank_mention_edit_5 = []
    H_Hits_mention_edit_5 = np.zeros((len(args.Hits)))

    H_Rank_mention_edit_3 = []
    H_inv_Rank_mention_edit_3 = []
    H_Hits_mention_edit_3 = np.zeros((len(args.Hits)))

    H_Rank_mention_edit_2 = []
    H_inv_Rank_mention_edit_2 = []
    H_Hits_mention_edit_2 = np.zeros((len(args.Hits)))


    T_Rank_mention = []
    T_inv_Rank_mention = []
    T_Hits_mention = np.zeros((len(args.Hits)))

    T_Rank_mention_edit_20 = []
    T_inv_Rank_mention_edit_20 = []
    T_Hits_mention_edit_20 = np.zeros((len(args.Hits)))

    T_Rank_mention_edit_10 = []
    T_inv_Rank_mention_edit_10 = []
    T_Hits_mention_edit_10 = np.zeros((len(args.Hits)))

    T_Rank_mention_edit_5 = []
    T_inv_Rank_mention_edit_5 = []
    T_Hits_mention_edit_5 = np.zeros((len(args.Hits)))

    T_Rank_mention_edit_3 = []
    T_inv_Rank_mention_edit_3 = []
    T_Hits_mention_edit_3 = np.zeros((len(args.Hits)))

    T_Rank_mention_edit_2 = []
    T_inv_Rank_mention_edit_2 = []
    T_Hits_mention_edit_2 = np.zeros((len(args.Hits)))

    head = test_trips[:, 0]
    rel = test_trips[:, 1]
    tail = test_trips[:, 2]
    id2ent = data.id2ent
    id2rel = data.id2rel
    true_clusts_ent = data.true_clusts
    entid2clustid = data.entid2clustid
    ent_filter = data.label_filter
    bs = args.batch_size

    if args.use_cuda:
        ents = ents.cuda()
        rel_id = rel_id.cuda()

    # pdb.set_trace()
    test_scores = np.zeros((test_trips.shape[0], entTotal))
    n_batches = int(test_trips.shape[0] / bs) + 1
    for i in range(n_batches):
        ent = head[i * bs:min((i + 1) * bs, test_trips.shape[0])]
        r = rel[i * bs:min((i + 1) * bs, test_trips.shape[0])]

        samples, e_batch, e_len, r_batch, r_len = get_next_batch_test(ent, r, args, data)
        samples = Variable(torch.from_numpy(samples))
        if args.use_cuda:
            samples = samples.cuda()
        scores = model.get_embed_my(samples, ents, e_batch, e_len, r_batch, r_len)
        test_scores[i * bs:min((i + 1) * bs, test_trips.shape[0]), :] = scores.cpu().data.numpy()

    if 'llama3' in args.LLMname:
        pipeline, terminators = load_model(args)
    else:
        pipeline, terminators = None, None


    with open('output/' + args.dataset + '/json_result_20.json', 'r') as f:
        # pdb.set_trace()
        json_result_20 = json.load(f)
    with open('output/' + args.dataset + '/json_result_10.json', 'r') as f:
        # pdb.set_trace()
        json_result_10 = json.load(f)
    json_result_5 = {}
    json_result_3 = {}
    json_result_2 = {}
    for j in range(test_trips.shape[0]):
    # for j in range(10):
        print("Evaluation Phase: sample {}/{} total samples".format(j + 1, test_trips.shape[0]), end="\r")
        sample_scores_nosort = -test_scores[j, :]

        # json_result[j] = []
        json_result_5[j] = []
        json_result_3[j] = []
        json_result_2[j] = []
        # pdb.set_trace()
        sample_scores = np.argsort(sample_scores_nosort)
        sample_scores_edit_20 = sample_scores.copy()
        # sample_scores_edit_10 = sample_scores.copy()
        # sample_scores_edit_5 = sample_scores.copy()
        # sample_scores_edit_3 = sample_scores.copy()
        # sample_scores_edit_2 = sample_scores.copy()

        _filter = []
        if (head[j], rel[j]) in ent_filter: _filter = ent_filter[(head[j], rel[j])]

        max_num = 2
        if j % 2 == 1:
            # pdb.set_trace()
            tail_j_text = data.id2ent[head[j]]
            rel_j_text = data.id2rel[rel[j]][9:]

            sample_scores_edit_20 = get_LLM_scores_predict(j, sample_scores, sample_scores_edit_20, json_result_20, max_num=20)
            # pdb.set_trace()
            sample_scores_edit_10 = sample_scores_edit_20.copy()
            sample_scores_edit_10 = get_LLM_scores_predict(j, sample_scores_edit_20, sample_scores_edit_10, json_result_10, max_num=10)

            sample_scores_edit_5 = sample_scores_edit_10.copy()
            sample_scores_edit_5, json_result_5 = get_LLM_scores_head(j, sample_scores_edit_10, sample_scores_edit_5, sample_scores_nosort, rel_j_text, tail_j_text,
                                                                        json_result_5, args, data, pipeline, terminators, max_num=5)
            sample_scores_edit_3 = sample_scores_edit_5.copy()
            sample_scores_edit_3, json_result_3 = get_LLM_scores_head(j, sample_scores_edit_5, sample_scores_edit_3, sample_scores_nosort, rel_j_text, tail_j_text,
                                                                      json_result_3, args, data, pipeline, terminators, max_num=3)

            sample_scores_edit_2 = sample_scores_edit_3.copy()
            sample_scores_edit_2, json_result_2 = get_LLM_scores_head(j, sample_scores_edit_3, sample_scores_edit_2, sample_scores_nosort, rel_j_text, tail_j_text,
                                                                      json_result_2, args, data, pipeline, terminators, max_num=2)

            # pdb.set_trace()
            H_t_clust_mention = set(true_clusts_ent[tail[j]])

            H_r_mention, H_h_mention = get_rank_mention(sample_scores, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention.append(H_r_mention)
            H_inv_Rank_mention.append(1 / H_r_mention)
            H_Hits_mention += H_h_mention
            #
            # H_r_mention_edit_20, H_h_mention_edit_20 = get_rank_mention(sample_scores_edit_20, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            # H_Rank_mention_edit_20.append(H_r_mention_edit_20)
            # H_inv_Rank_mention_edit_20.append(1 / H_r_mention_edit_20)
            # H_Hits_mention_edit_20 += H_h_mention_edit_20

            H_r_mention_edit_10, H_h_mention_edit_10 = get_rank_mention(sample_scores_edit_10, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention_edit_10.append(H_r_mention_edit_10)
            H_inv_Rank_mention_edit_10.append(1 / H_r_mention_edit_10)
            H_Hits_mention_edit_10 += H_h_mention_edit_10

            H_r_mention_edit_5, H_h_mention_edit_5 = get_rank_mention(sample_scores_edit_5, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention_edit_5.append(H_r_mention_edit_5)
            H_inv_Rank_mention_edit_5.append(1 / H_r_mention_edit_5)
            H_Hits_mention_edit_5 += H_h_mention_edit_5

            H_r_mention_edit_3, H_h_mention_edit_3 = get_rank_mention(sample_scores_edit_3, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention_edit_3.append(H_r_mention_edit_3)
            H_inv_Rank_mention_edit_3.append(1 / H_r_mention_edit_3)
            H_Hits_mention_edit_3 += H_h_mention_edit_3

            H_r_mention_edit_2, H_h_mention_edit_2 = get_rank_mention(sample_scores_edit_2, H_t_clust_mention, args.Hits, entid2clustid, _filter)
            H_Rank_mention_edit_2.append(H_r_mention_edit_2)
            H_inv_Rank_mention_edit_2.append(1 / H_r_mention_edit_2)
            H_Hits_mention_edit_2 += H_h_mention_edit_2

            print("head: "+str(H_Rank_mention)+","+str(H_Rank_mention_edit_10)+","+str(H_Rank_mention_edit_5)+","+str(H_Rank_mention_edit_3)+","+str(H_Rank_mention_edit_2)+"\n")
            # print("head: " + str(H_Rank_mention) + "," + str(H_Rank_mention_edit_20) + "," + str(H_Rank_mention_edit_10) + "\n")

        else:
            head_j_text = data.id2ent[head[j]]
            rel_j_text = data.id2rel[rel[j]]

            # pdb.set_trace()
            sample_scores_edit_20 = get_LLM_scores_predict(j, sample_scores, sample_scores_edit_20, json_result_20, max_num=20)

            sample_scores_edit_10 = sample_scores_edit_20.copy()
            sample_scores_edit_10 = get_LLM_scores_predict(j, sample_scores_edit_20, sample_scores_edit_10, json_result_10, max_num=10)

            sample_scores_edit_5 = sample_scores_edit_10.copy()
            sample_scores_edit_5, json_result_5 = get_LLM_scores_tail(j, sample_scores_edit_10, sample_scores_edit_5, sample_scores_nosort, rel_j_text, head_j_text,
                                                                        json_result_5, args, data, pipeline, terminators, max_num=5)

            sample_scores_edit_3 = sample_scores_edit_5.copy()
            sample_scores_edit_3, json_result_3 = get_LLM_scores_tail(j, sample_scores_edit_5, sample_scores_edit_3, sample_scores_nosort, rel_j_text, head_j_text,
                                                                      json_result_3, args, data, pipeline, terminators, max_num=3)

            sample_scores_edit_2 = sample_scores_edit_3.copy()
            sample_scores_edit_2, json_result_2 = get_LLM_scores_tail(j, sample_scores_edit_3, sample_scores_edit_2, sample_scores_nosort, rel_j_text, head_j_text,
                                                                      json_result_2, args, data, pipeline, terminators, max_num=2)

            # pdb.set_trace()
            T_t_clust_mention = set(true_clusts_ent[tail[j]])

            T_r_mention, T_h_mention = get_rank_mention(sample_scores, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention.append(T_r_mention)
            T_inv_Rank_mention.append(1 / T_r_mention)
            T_Hits_mention += T_h_mention

            # T_r_mention_edit_20, T_h_mention_edit_20 = get_rank_mention(sample_scores_edit_20, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            # T_Rank_mention_edit_20.append(T_r_mention_edit_20)
            # T_inv_Rank_mention_edit_20.append(1 / T_r_mention_edit_20)
            # T_Hits_mention_edit_20 += T_h_mention_edit_20

            T_r_mention_edit_10, T_h_mention_edit_10 = get_rank_mention(sample_scores_edit_10, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention_edit_10.append(T_r_mention_edit_10)
            T_inv_Rank_mention_edit_10.append(1 / T_r_mention_edit_10)
            T_Hits_mention_edit_10 += T_h_mention_edit_10

            T_r_mention_edit_5, T_h_mention_edit_5 = get_rank_mention(sample_scores_edit_5, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention_edit_5.append(T_r_mention_edit_5)
            T_inv_Rank_mention_edit_5.append(1 / T_r_mention_edit_5)
            T_Hits_mention_edit_5 += T_h_mention_edit_5

            T_r_mention_edit_3, T_h_mention_edit_3 = get_rank_mention(sample_scores_edit_3, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention_edit_3.append(T_r_mention_edit_3)
            T_inv_Rank_mention_edit_3.append(1 / T_r_mention_edit_3)
            T_Hits_mention_edit_3 += T_h_mention_edit_3

            T_r_mention_edit_2, T_h_mention_edit_2 = get_rank_mention(sample_scores_edit_2, T_t_clust_mention, args.Hits, entid2clustid, _filter)
            T_Rank_mention_edit_2.append(T_r_mention_edit_2)
            T_inv_Rank_mention_edit_2.append(1 / T_r_mention_edit_2)
            T_Hits_mention_edit_2 += T_h_mention_edit_2

            print("tail: " + str(T_Rank_mention) + "," + str(T_Rank_mention_edit_10) + "," + str(T_Rank_mention_edit_5) + "," + str(T_Rank_mention_edit_3)+ "," + str(T_Rank_mention_edit_2) + "\n")
            # print("tail: " + str(T_Rank_mention) + "," + str(T_Rank_mention_edit_20) + "," + str(T_Rank_mention_edit_10) + "\n")


    with open('output/' + args.dataset + '/result_LLM.txt', 'a', encoding='utf-8') as f:
        f.write('***********************************************\n')
        # f.write(str(np.mean(np.array(H_Rank_mention))) + '\t')
        # f.write(str(np.mean(np.array(H_inv_Rank_mention))) + '\t')
        # for i, hits in enumerate(args.Hits):
        #     f.write(str(H_Hits_mention[i] / len(H_Rank_mention)) + '\t')
        # f.write('\n')
        # f.write(str(np.mean(np.array(T_Rank_mention))) + '\t')
        # f.write(str(np.mean(np.array(T_inv_Rank_mention))) + '\t')
        # for i, hits in enumerate(args.Hits):
        #     f.write(str(T_Hits_mention[i] / len(T_Rank_mention)) + '\t')
        # f.write('\n')

        # f.write(str(np.mean(np.array(H_Rank_mention_edit_20))) + '\t')
        # f.write(str(np.mean(np.array(H_inv_Rank_mention_edit_20))) + '\t')
        # for i, hits in enumerate(args.Hits):
        #     f.write(str(H_Hits_mention_edit_20[i] / len(H_Rank_mention_edit_20)) + '\t')
        # f.write('\n')
        # f.write(str(np.mean(np.array(T_Rank_mention_edit_20))) + '\t')
        # f.write(str(np.mean(np.array(T_inv_Rank_mention_edit_20))) + '\t')
        # for i, hits in enumerate(args.Hits):
        #     f.write(str(T_Hits_mention_edit_20[i] / len(T_Rank_mention_edit_20)) + '\t')
        # f.write('\n')

        f.write(str(np.mean(np.array(H_Rank_mention_edit_10))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention_edit_10))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention_edit_10[i] / len(H_Rank_mention_edit_10)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention_edit_10))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention_edit_10))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention_edit_10[i] / len(T_Rank_mention_edit_10)) + '\t')
        f.write('\n')

        f.write(str(np.mean(np.array(H_Rank_mention_edit_5))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention_edit_5))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention_edit_5[i] / len(H_Rank_mention_edit_5)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention_edit_5))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention_edit_5))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention_edit_5[i] / len(T_Rank_mention_edit_5)) + '\t')
        f.write('\n')

        f.write(str(np.mean(np.array(H_Rank_mention_edit_3))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention_edit_3))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention_edit_3[i] / len(H_Rank_mention_edit_3)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention_edit_3))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention_edit_3))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention_edit_3[i] / len(T_Rank_mention_edit_3)) + '\t')
        f.write('\n')

        f.write(str(np.mean(np.array(H_Rank_mention_edit_2))) + '\t')
        f.write(str(np.mean(np.array(H_inv_Rank_mention_edit_2))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(H_Hits_mention_edit_2[i] / len(H_Rank_mention_edit_2)) + '\t')
        f.write('\n')
        f.write(str(np.mean(np.array(T_Rank_mention_edit_2))) + '\t')
        f.write(str(np.mean(np.array(T_inv_Rank_mention_edit_2))) + '\t')
        for i, hits in enumerate(args.Hits):
            f.write(str(T_Hits_mention_edit_2[i] / len(T_Rank_mention_edit_2)) + '\t')
        f.write('\n')

        f.write('***********************************************\n')


    with open('output/' + args.dataset + '/json_result_5.json', 'w', encoding='utf-8') as f:
        json.dump(json_result_5, f)
    with open('output/' + args.dataset + '/json_result_3.json', 'w', encoding='utf-8') as f:
        json.dump(json_result_3, f)
    with open('output/' + args.dataset + '/json_result_2.json', 'w', encoding='utf-8') as f:
        json.dump(json_result_2, f)


