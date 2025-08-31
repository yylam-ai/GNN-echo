import os
import numpy as np
import argparse
import time
import copy

import torch
import torch.nn.functional as F
from torch.optim import lr_scheduler
from tensorboardX import SummaryWriter

from imports.ABIDEDataset import ABIDEDataset
from torch_geometric.data import DataLoader
from net.braingnn import Network
from imports.utils import train_val_test_split
from sklearn.metrics import classification_report, confusion_matrix

# --- Keep constants, device setup, and function definitions at the top level ---

# Set seed for reproducibility
torch.manual_seed(123)

EPS = 1e-10

# --- MODIFICATION 1: Updated Device Selection Logic ---
# Check for CUDA, then for Apple's Metal Performance Shaders (MPS), and fall back to CPU
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using CUDA GPU")
# elif torch.backends.mps.is_available():
#     device = torch.device("mps")
#     print("Using Apple's MPS GPU")
else:
    device = torch.device("cpu")
    print("Using CPU")
# ---------------------------------------------------------


############################### Define Other Loss Functions ########################################
def topk_loss(s,ratio):
    if ratio > 0.5:
        ratio = 1-ratio
    s = s.sort(dim=1).values
    res =  -torch.log(s[:,-int(s.size(1)*ratio):]+EPS).mean() -torch.log(1-s[:,:int(s.size(1)*ratio)]+EPS).mean()
    return res


def consist_loss(s):
    if len(s) == 0:
        return 0
    s = torch.sigmoid(s)
    W = torch.ones(s.shape[0],s.shape[0])
    D = torch.eye(s.shape[0])*torch.sum(W,dim=1)
    L = D-W
    L = L.to(device) # Ensure the Laplacian matrix is on the correct device
    res = torch.trace(torch.transpose(s,0,1) @ L @ s)/(s.shape[0]*s.shape[0])
    return res

###################### Network Training Function#####################################
def train(epoch, model, loader, optimizer, scheduler, writer, opt):
    print('train...........')
    # scheduler.step() # Note: It's common to call scheduler.step() after the epoch loop

    for param_group in optimizer.param_groups:
        print("LR", param_group['lr'])
    model.train()
    s1_list = []
    s2_list = []
    loss_all = 0
    step = 0
    for data in loader:
        data = data.to(device) # Move data to the selected device (CPU, CUDA, or MPS)
        optimizer.zero_grad()
        output, w1, w2, s1, s2 = model(data.x, data.edge_index, data.batch, data.edge_attr, data.pos)
        s1_list.append(s1.view(-1).detach().cpu().numpy())
        s2_list.append(s2.view(-1).detach().cpu().numpy())

        loss_c = F.nll_loss(output, data.y)

        loss_p1 = (torch.norm(w1, p=2)-1) ** 2
        loss_p2 = (torch.norm(w2, p=2)-1) ** 2
        loss_tpk1 = topk_loss(s1,opt.ratio)
        loss_tpk2 = topk_loss(s2,opt.ratio)
        loss_consist = 0
        for c in range(opt.nclass):
            loss_consist += consist_loss(s1[data.y == c])
        loss = opt.lamb0*loss_c + opt.lamb1 * loss_p1 + opt.lamb2 * loss_p2 \
                   + opt.lamb3 * loss_tpk1 + opt.lamb4 *loss_tpk2 + opt.lamb5* loss_consist
        writer.add_scalar('train/classification_loss', loss_c, epoch*len(loader)+step)
        writer.add_scalar('train/unit_loss1', loss_p1, epoch*len(loader)+step)
        writer.add_scalar('train/unit_loss2', loss_p2, epoch*len(loader)+step)
        writer.add_scalar('train/TopK_loss1', loss_tpk1, epoch*len(loader)+step)
        writer.add_scalar('train/TopK_loss2', loss_tpk2, epoch*len(loader)+step)
        writer.add_scalar('train/GCL_loss', loss_consist, epoch*len(loader)+step)
        step = step + 1

        loss.backward()
        loss_all += loss.item() * data.num_graphs
        optimizer.step()

    s1_arr = np.hstack(s1_list)
    s2_arr = np.hstack(s2_list)
    return loss_all / len(loader.dataset), s1_arr, s2_arr ,w1,w2


###################### Network Testing Function#####################################
def test_acc(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad(): # Use no_grad for inference to save memory and compute
        for data in loader:
            data = data.to(device)
            outputs= model(data.x, data.edge_index, data.batch, data.edge_attr,data.pos)
            pred = outputs[0].max(dim=1)[1]
            correct += pred.eq(data.y).sum().item()

    return correct / len(loader.dataset)

def test_loss(model, loader, opt):
    print('testing...........')
    model.eval()
    loss_all = 0
    with torch.no_grad(): # Use no_grad for inference
        for data in loader:
            data = data.to(device)
            output, w1, w2, s1, s2= model(data.x, data.edge_index, data.batch, data.edge_attr,data.pos)
            loss_c = F.nll_loss(output, data.y)

            loss_p1 = (torch.norm(w1, p=2)-1) ** 2
            loss_p2 = (torch.norm(w2, p=2)-1) ** 2
            loss_tpk1 = topk_loss(s1,opt.ratio)
            loss_tpk2 = topk_loss(s2,opt.ratio)
            loss_consist = 0
            for c in range(opt.nclass):
                loss_consist += consist_loss(s1[data.y == c])
            loss = opt.lamb0*loss_c + opt.lamb1 * loss_p1 + opt.lamb2 * loss_p2 \
                       + opt.lamb3 * loss_tpk1 + opt.lamb4 *loss_tpk2 + opt.lamb5* loss_consist

            loss_all += loss.item() * data.num_graphs
    return loss_all / len(loader.dataset)


# --- Main execution logic goes into a function ---
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=0, help='starting epoch')
    parser.add_argument('--n_epochs', type=int, default=100, help='number of epochs of training')
    parser.add_argument('--batchSize', type=int, default=8, help='size of the batches')
    parser.add_argument('--dataroot', type=str, default='data/ABIDE_pcp/cpac/filt_noglobal', help='root directory of the dataset')
    parser.add_argument('--fold', type=int, default=0, help='training which fold')
    parser.add_argument('--lr', type = float, default=0.01, help='learning rate')
    parser.add_argument('--stepsize', type=int, default=20, help='scheduler step size')
    parser.add_argument('--gamma', type=float, default=0.5, help='scheduler shrinking rate')
    parser.add_argument('--weightdecay', type=float, default=5e-3, help='regularization')
    parser.add_argument('--lamb0', type=float, default=1, help='classification loss weight')
    parser.add_argument('--lamb1', type=float, default=0, help='s1 unit regularization')
    parser.add_argument('--lamb2', type=float, default=0, help='s2 unit regularization')
    parser.add_argument('--lamb3', type=float, default=0.1, help='s1 entropy regularization')
    parser.add_argument('--lamb4', type=float, default=0.1, help='s2 entropy regularization')
    parser.add_argument('--lamb5', type=float, default=0.1, help='s1 consistence regularization')
    parser.add_argument('--layer', type=int, default=2, help='number of GNN layers')
    parser.add_argument('--ratio', type=float, default=0.5, help='pooling ratio')
    parser.add_argument('--indim', type=int, default=200, help='feature dim')
    parser.add_argument('--nroi', type=int, default=200, help='num of ROIs')
    parser.add_argument('--nclass', type=int, default=2, help='num of classes')
    parser.add_argument('--load_model', type=bool, default=True)
    parser.add_argument('--save_model', type=bool, default=True)
    parser.add_argument('--optim', type=str, default='Adam', help='optimization method: SGD, Adam')
    parser.add_argument('--save_path', type=str, default='./model/', help='path to save model')
    opt = parser.parse_args()

    if not os.path.exists(opt.save_path):
        os.makedirs(opt.save_path)

    #################### Parameter Initialization #######################
    path = opt.dataroot
    name = 'ABIDE_pcp'
    save_model = opt.save_model
    load_model = opt.load_model
    opt_method = opt.optim
    num_epoch = opt.n_epochs
    fold = opt.fold
    writer = SummaryWriter(os.path.join('./log',str(fold)))

    ################## Define Dataloader ##################################
    dataset = ABIDEDataset(path,name)
    dataset.data.y = dataset.data.y.squeeze()
    dataset.data.x[dataset.data.x == float('inf')] = 0

    tr_index,val_index,te_index = train_val_test_split(fold=fold)
    train_dataset = dataset[tr_index]
    val_dataset = dataset[val_index]
    test_dataset = dataset[te_index]

    # --- MODIFICATION 2: Note on num_workers ---
    # On macOS with MPS, it's safest to keep num_workers=0 to avoid multiprocessing conflicts.
    # Your code already does this, which is great.
    train_loader = DataLoader(train_dataset,batch_size=opt.batchSize, shuffle= True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=opt.batchSize, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=opt.batchSize, shuffle=False, num_workers=0)
    # -------------------------------------------

    ############### Define Graph Deep Learning Network ##########################
    model = Network(opt.indim,opt.ratio,opt.nclass).to(device)
    print(model)
    print(f"Model moved to device: {next(model.parameters()).device}")


    if opt_method == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr= opt.lr, weight_decay=opt.weightdecay)
    elif opt_method == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr =opt.lr, momentum = 0.9, weight_decay=opt.weightdecay, nesterov = True)

    scheduler = lr_scheduler.StepLR(optimizer, step_size=opt.stepsize, gamma=opt.gamma)

    #######################################################################################
    ############################   Model Training #########################################
    #######################################################################################
    best_model_wts = copy.deepcopy(model.state_dict())
    best_loss = 1e10
    # for epoch in range(opt.epoch, num_epoch):
    #     since  = time.time()
    #     tr_loss, s1_arr, s2_arr, w1, w2 = train(epoch, model, train_loader, optimizer, scheduler, writer, opt)
    #     tr_acc = test_acc(model, train_loader)
    #     val_acc = test_acc(model, val_loader)
    #     val_loss = test_loss(model, val_loader, opt)
        
    #     # It's standard practice to call the scheduler step after the optimizer step in each epoch
    #     scheduler.step()

    #     time_elapsed = time.time() - since
    #     print('*====**')
    #     print('{:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    #     print('Epoch: {:03d}, Train Loss: {:.7f}, '
    #           'Train Acc: {:.7f}, Val Loss: {:.7f}, Val Acc: {:.7f}'.format(epoch, tr_loss,
    #                                                        tr_acc, val_loss, val_acc))

    #     writer.add_scalars('Acc',{'train_acc':tr_acc,'val_acc':val_acc},  epoch)
    #     writer.add_scalars('Loss', {'train_loss': tr_loss, 'val_loss': val_loss},  epoch)
    #     writer.add_histogram('Hist/hist_s1', s1_arr, epoch)
    #     writer.add_histogram('Hist/hist_s2', s2_arr, epoch)

    #     if val_loss < best_loss and epoch > 5:
    #         print("saving best model")
    #         best_loss = val_loss
    #         best_model_wts = copy.deepcopy(model.state_dict())
    #         if save_model:
    #             torch.save(best_model_wts, os.path.join(opt.save_path,str(fold)+'.pth'))

    #######################################################################################
    ######################### Testing on testing set ######################################
    #######################################################################################

    if load_model:
        print("\nLoading model for validation testing...")
        model = Network(opt.indim,opt.ratio,opt.nclass).to(device)
        model.load_state_dict(torch.load(os.path.join(opt.save_path,str(fold)+'.pth'), map_location=device))
        model.eval()
        preds = []
        trues_list = []
        with torch.no_grad():
            for data in val_loader:
                data = data.to(device)
                outputs= model(data.x, data.edge_index, data.batch, data.edge_attr,data.pos)
                pred = outputs[0].max(1)[1]
                preds.append(pred.cpu().detach().numpy())
                trues_list.append(data.y.cpu().detach().numpy())

        preds = np.concatenate(preds,axis=0)
        trues = np.concatenate(trues_list, axis=0)
        cm = confusion_matrix(trues,preds)
        print("Confusion matrix on validation set")
        print(cm)
        print(classification_report(trues, preds))

    else:
       print("\nLoading best model for final test set evaluation...")
       model.load_state_dict(best_model_wts)
       model.eval()
       test_accuracy = test_acc(model, test_loader)
       test_l= test_loss(model, test_loader, opt)
       print("===========================")
       print("Test Acc: {:.7f}, Test Loss: {:.7f} ".format(test_accuracy, test_l))
       print(opt)


# --- This is the guard that solves the problem ---
if __name__ == '__main__':
    main()