#### Import all the supporting classes

import argparse
import numpy as np

from utils import *
from encoder import GRUEncoder
from data import load_data
# from models import ConvE, TransE, DistMult, ComplEx, RotatE
from models.ConvE import ConvE
from models.TransE import TransE
from models.ComplEx import ComplEx
from models.DistMult import DistMult
from moe import MOE
import torch
import time
import pdb

import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    # dgl.seed(seed)
    # dgl.random.seed(seed)

    # random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # torch.use_deterministic_algorithms(True) # for other torch version
    # torch.set_deterministic(True) # for torch1.7.1

    # generator = torch.Generator()
    # generator.manual_seed(seed)
    # return generator
def evaluate_withLLM_relationtype(args, kge_path, output_path):
	data = torch.load(kge_path + '/data.pth')
	args.pad_id = data.word2id['<PAD>']
	args.num_nodes = len(data.ent2id)
	args.num_rels = len(data.rel2id)
	if torch.cuda.is_available():
		args.use_cuda = True
	else:
		args.use_cuda = False

	file_path = output_path + '/predict_LLM_final_detail.txt'
	H_Rank_mention, H_Rank_mention_edit, T_Rank_mention, T_Rank_mention_edit = extract_data_from_txt(file_path)
	relid2type = data.get_relation_type(args.data_files['rel2type_path'], data.rel2id)

	evaluate_final_withLLM_relationtype(args.num_nodes, args.num_rels, data.test_trips, args, data, output_path,
										H_Rank_mention_edit, T_Rank_mention_edit, relid2type)


def evaluate_withLLM(args, kge_path, output_path):
	data = torch.load(kge_path + '/data.pth')
	args.pad_id = data.word2id['<PAD>']
	args.num_nodes = len(data.ent2id)
	args.num_rels = len(data.rel2id)
	if torch.cuda.is_available():
		args.use_cuda = True
	else:
		args.use_cuda = False

	# print(output_path)
	model = torch.load(kge_path + '/best_model.pth')
	if args.use_cuda:
		model.cuda()
	model.eval()
	evaluate_final_withLLM_cross(model, args.num_nodes, args.num_rels, data.test_trips, args, data, output_path)
	# evaluate_final_withLLM_progressive(model, args.num_nodes, args.num_rels, data.test_trips, args, data, output_path)
	# evaluate_final_withLLM_8(model, args.num_nodes, args.num_rels, data.test_trips, args, data, output_path)
	# evaluate_final_withLLM_2turns(model, args.num_nodes, args.num_rels, data.test_trips, args, data)
	# evaluate_final_withLLM_onlyresult(model, args.num_nodes, args.num_rels, data.test_trips, args, data)
	# evaluate_final_withLLM_onlyresult2turns(model, args.num_nodes, args.num_rels, data.test_trips, args, data)


def evaluate_onlykge(args, kge_path, output_path):
    data = torch.load(kge_path + '/data.pth')
    args.pad_id = data.word2id['<PAD>']
    args.num_nodes = len(data.ent2id)
    args.num_rels = len(data.rel2id)
    if torch.cuda.is_available():
        args.use_cuda = True
    else:
        args.use_cuda = False

    model = torch.load(kge_path + '/best_model.pth')
    if args.use_cuda:
        model.cuda()
    model.eval()
    start_time = time.time()
    evaluate_final(model, args.num_nodes, args.num_rels, data.test_trips, args, data, output_path)
    end_time = time.time()
    print(end_time-start_time)

def main(args, output_path):
	data = torch.load('pretrained/' + args.dataset + '/data.pth')
	# self_triples = data.get_self_triples(data.id2ent, data.rel2id)
	# data.train_trips, data.label_graph, data.label_graph_rel = data.get_train_triples(
	# 	data.data_files["train_trip_path"],
	# 	data.entid2clustid, data.rel2id,
	# 	data.id2rel, self_triples)
	# data = load_data(args)
	args.pad_id = data.word2id['<PAD>']
	args.num_nodes = len(data.ent2id)
	args.num_rels = len(data.rel2id)
	if torch.cuda.is_available(): args.use_cuda = True
	else: args.use_cuda = False

	model_func = {
		'ConvE': ConvE,
		'TransE': TransE,
		'DistMult': DistMult,
		'ComplEx': ComplEx
	}

	# pdb.set_trace()

	if args.kge in model_func:
		model = model_func[args.kge](args, data.embed_matrix, data.rel2word, data.ent2word)
	elif "MOE_LLM" in args.kge:
		model = MOE_LLM(args,data.embed_matrix,data.rel2word, data.ent2word)
	else:
		model = MOE(args,data.embed_matrix,data.rel2word, data.ent2word)
	if args.use_cuda:
		model.cuda()

	model_dict = model.state_dict()
	load_pretrained_dict = torch.load('pretrained/' + args.dataset + '/'+ args.kge + '/neg_best_model.pth')
	load_pretrained_dict = load_pretrained_dict['state_dict']

	pretrained_dict = {k: v for k, v in load_pretrained_dict.items() if k in model_dict}

	model_dict.update(pretrained_dict)
	model.load_state_dict(model_dict)
	model.eval()
	_, _, _ = evaluate(model, args.num_nodes, args.num_rels, data.valid_trips, args, data)
	_, _, _ = evaluate(model, args.num_nodes, args.num_rels, data.test_trips, args, data)

	optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
	# scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode = 'max',factor = 0.5, patience = 2)

	train_pairs = list(data.label_graph.keys())
	train_id = np.arange(len(train_pairs))

	node_id = torch.arange(0, args.num_nodes, dtype=torch.long)
	rel_id = torch.arange(0, args.num_rels, dtype=torch.long)
	if args.use_cuda:
		node_id = node_id.cuda()

	best_epoch = 0
	best_hit1 = 0.0
	best_hit10 = 0.0
	best_hit50 = 0.0
	count = 0
	for epoch in range(args.n_epochs):
		model.train()
		if count >= args.early_stop: break
		epoch_loss = 0
		permute = np.random.permutation(train_id)
		train_id = train_id[permute]
		n_batches = train_id.shape[0]//args.batch_size

		for i in range(n_batches):
			id_list = train_id[i*args.batch_size:(i+1)*args.batch_size]
			samples,labels, e_batch, e_len, r_batch, r_len = get_next_batch(id_list, data, args, train_pairs)

			samples = Variable(torch.from_numpy(samples))
			labels = Variable(torch.from_numpy(labels).float())
			if args.use_cuda:
				samples = samples.cuda()
				labels = labels.cuda()

			optimizer.zero_grad()
			loss = model(samples, node_id, e_batch, e_len, r_batch, r_len, labels)

			loss.backward()
			print("batch {}/{} batches, batch_loss: {}".format(i,n_batches,(loss.data).cpu().numpy()),end='\r')
			torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
			optimizer.step()
			epoch_loss += (loss.data).cpu().numpy()
		print("epoch {}/{} total epochs, epoch_loss: {}".format(epoch+1,args.n_epochs,epoch_loss/n_batches))

		if epoch > 5:
			if (epoch + 1)%args.eval_epoch==0:
				model.eval()
				hit1, hit10, hit50 = evaluate(model, args.num_nodes, args.num_rels, data.valid_trips, args, data)
				if hit1 > best_hit1:
					count = 0
				elif (hit1 == best_hit1) and (hit10 > best_hit10):
					count = 0
				elif (hit1 == best_hit1) and (hit10 == best_hit10) and (hit50 > best_hit50):
					count = 0
				else:
					count += 1

				if count == 0:
					best_hit1 = hit1
					best_hit10 = hit10
					best_hit50 = hit50
					best_epoch = epoch

					torch.save(model, output_path + '/best_model.pth')
					torch.save(data, output_path + '/data.pth')
					torch.save(optimizer, output_path + '/optimizer.pth')
				# torch.save({'state_dict': model.state_dict(), 'epoch': epoch}, 'output/best_model.pth')

				print("Best hit1: {}, Best epoch: {}".format(best_hit1, best_epoch))

			# scheduler.step(best_epoch)


	### Get Embeddings
	print("Test Set Evaluation ---")
	model = torch.load(output_path + '/best_model.pth')
	model.eval()
	evaluate_final(model, args.num_nodes, args.num_rels, data.test_trips, args, data, output_path)

import ast
def casestudy(args, cass_path):
	with open(cass_path + 'predict_LLM_final_detail.txt', 'r') as f:
		all_lines = f.readlines()
		head_H_Rank_mention = ast.literal_eval(all_lines[1])
		head_H_Rank_mention_edit = ast.literal_eval(all_lines[2])
		tail_T_Rank_mention = ast.literal_eval(all_lines[4])
		tail_T_Rank_mention_edit = ast.literal_eval(all_lines[5])

		head_morethan30 = 0
		head_equal = 0
		head_success = 0
		head_fail = 0
		head_fail_list=[]
		i = 0
		for head in head_H_Rank_mention:
			if head>30:
				head_morethan30 += 1
			elif head > head_H_Rank_mention_edit[i]:
				head_success += 1
			elif head == head_H_Rank_mention_edit[i]:
				head_equal += 1
			else:
				head_fail += 1
				head_fail_list.append(i)
			i+=1

		tail_morethan30 = 0
		tail_equal = 0
		tail_success = 0
		tail_fail = 0
		tail_fail_list = []
		i = 0
		for tail in tail_T_Rank_mention:
			if tail > 30:
				tail_morethan30 += 1
			elif tail > tail_T_Rank_mention_edit[i]:
				tail_success += 1
			elif tail == tail_T_Rank_mention_edit[i]:
				tail_equal += 1
			else:
				tail_fail += 1
				tail_fail_list.append(i)
			i+=1

		print(head_morethan30)
		print(head_equal)
		print(head_success)
		print(head_fail)

		print(tail_morethan30)
		print(tail_equal)
		print(tail_success)
		print(tail_fail)

		print(head_fail_list)
		print(tail_fail_list)




if __name__ == '__main__':
	parser = argparse.ArgumentParser(description='TernaryCl')

	### Dataset choice
	parser.add_argument('-dataset', 	    dest='dataset', 	    default='ReVerb20K', help='Dataset Choice')

	### Data Paths
	parser.add_argument('-data_path',       dest='data_path',       default='../Data', 			help='Data folder')

	#### Hyper-parameters
	parser.add_argument('-nfeats',      dest='nfeats',       default=300,   type=int,       help='Embedding Dimensions')
	parser.add_argument('-nheads',      dest='nheads',       default=3,     type=int,       help='multi-head attantion in GAT')
	parser.add_argument('-num_layers',  dest='num_layers',   default=1,     type=int,       help='No. of layers in encoder network')
	parser.add_argument('-bidirectional',  dest='bidirectional',   default=True,     type=bool,       help='type of encoder network')
	parser.add_argument('-poolType',    dest='poolType',     default='last',choices=['last','max','mean'], help='pooling operation for encoder network')
	parser.add_argument('-dropout',     dest='dropout',      default=0.5,   type=float,     help='Dropout')
	parser.add_argument('-reg_param',   dest='reg_param',    default=0.0,   type=float,     help='regularization parameter')
	parser.add_argument('-lr',          dest='lr',           default=0.00005, type=float,     help='learning rate')
	parser.add_argument('-p_norm',      dest='p_norm',       default=1,     type=int,       help='TransE scoring function')
	parser.add_argument('-batch_size',  dest='batch_size',   default=128,   type=int,       help='batch size for training')
	parser.add_argument('-neg_samples', dest='neg_samples',  default=10,    type=int,       help='No of Negative Samples for TransE')
	parser.add_argument('-n_epochs',    dest='n_epochs',     default=500,   type=int,       help='maximum no. of epochs')
	parser.add_argument('-grad_norm',   dest='grad_norm',    default=1.0,   type=float,     help='gradient clipping')
	parser.add_argument('-eval_epoch',  dest='eval_epoch',   default=1,     type=int,       help='Interval for evaluating on validation dataset')
	parser.add_argument('-Hits',        dest='Hits',         default= [1,3,5,10,15,20,25,30,50,70,100],           help='Choice of n in Hits@n')
	parser.add_argument('-early_stop',  dest='early_stop',   default=50,    type=int,       help='Stopping training after validation performance stops improving')
	parser.add_argument('-my', dest='my', default=True, type=bool)
	parser.add_argument('--gamma', default=10, type=float)
	parser.add_argument('-seed', default=1234, type=int)

	parser.add_argument("--LLMname", type=str, default="all", help="llama3, llama3.1, qwen, ChatGPT")
	parser.add_argument("--LLMtype", type=str, default=None)
	parser.add_argument("--kge", type=str, default="MOE_LLM", help="MOE, MOE_LLM")
	parser.add_argument('--temp', dest='temp', default=0.05, type=float, help='temp for cl')
	parser.add_argument('--num_experts', default=4, type=int)
	parser.add_argument('--top_k', default=2, type=int)
	parser.add_argument("--PTFTLLM", type=str, default="LLM", help="FT, FT_eval, LLM")
	parser.add_argument('--M_all', default=30, type=int)
	parser.add_argument('--N_each', default=10, type=int)
	parser.add_argument('--factor', default=0.2, type=float)

	args = parser.parse_args()


	args.data_files = {
	'ent2id_path'       : args.data_path + '/' + args.dataset + '/ent2id.txt',
	'rel2id_path'       : args.data_path + '/' + args.dataset + '/rel2id.txt',
	'rel2type_path': args.data_path + '/' + args.dataset + '/rel2type.txt',
	'train_trip_path'   : args.data_path + '/' + args.dataset + '/train_trip.txt',
	'test_trip_path'    : args.data_path + '/' + args.dataset + '/test_trip.txt',
	'valid_trip_path'   : args.data_path + '/' + args.dataset + '/valid_trip.txt',
	'gold_npclust_path' : args.data_path + '/' + args.dataset + '/gold_npclust.txt',
	'glove_path'        : args.data_path + '/glove/glove.6B.300d.txt',
	'sd_kgtext2okgtext_ent': args.data_path + '/' + args.dataset +'/syn/sd_kgtext2okgtext_ent.json'
	}

	# args.model_path = "ConvE" + "-" + args.CN + "_modelpath.pth"

	set_seed(args.seed)
	kge_path = 'output/' + args.dataset + '/' + args.kge
	output_path = 'output/' + args.dataset + '/' + args.kge + '_' + str(args.M_all) + '_' + str(args.N_each) + '_' + str(args.factor)
	if not os.path.exists(output_path):
		os.makedirs(output_path)

	print(args.kge)
	print(args.PTFTLLM)
	print(args.LLMname)
	print(output_path)

	cass_path = 'output/newolp/MOEE_all_progressive/'
	casestudy(args, cass_path)
	# if args.PTFTLLM == "LLM":
	# 	evaluate_withLLM(args, kge_path, output_path)
	# elif args.PTFTLLM == "relationtype":
	# 	output_path = 'output/' + args.dataset + '/MOEE_all'
	# 	evaluate_withLLM_relationtype(args, kge_path, output_path)
	# elif args.PTFTLLM == "FT_eval":
	# 	evaluate_onlykge(args, kge_path, output_path)
	# else:
	# 	main(args, output_path)
