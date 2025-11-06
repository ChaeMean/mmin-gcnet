import os
import time
import numpy as np
from opts.get_opts import Options
from data import create_dataset_with_args
from models import create_model
from utils.logger import get_logger, ResultRecorder
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix
import torch


def make_path(path):
    if not os.path.exists(path):
        os.makedirs(path)

def __multiclass_acc(y_pred, y_true):
    """
    Compute the multiclass accuracy w.r.t. groundtruth

    :param preds: Float array representing the predictions, dimension (N,)
    :param truths: Float/int array representing the groundtruth classes, dimension (N,)
    :return: Classification accuracy
    """
    return np.sum(np.round(y_pred) == np.round(y_true)) / float(len(y_true))

# for iemocap eval
def eval_classif(model, val_iter, is_save=False, phase='test'):
    model.eval()
    preds, labels = [], []
    for data in val_iter:
        model.set_input(data)
        model.test()
        # 분류: argmax
        p = model.pred.argmax(dim=1).detach().cpu().numpy()
        y = data['label'].detach().cpu().numpy()
        preds.append(p); labels.append(y)
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    acc = accuracy_score(labels, preds)
    uar = recall_score(labels, preds, average='macro')
    f1  = f1_score(labels, preds, average='macro')
    cm  = confusion_matrix(labels, preds)
    model.train()
    if is_save:
        sd = model.save_dir
        np.save(f"{sd}/{phase}_pred.npy", preds)
        np.save(f"{sd}/{phase}_label.npy", labels)
    return acc, uar, f1, cm

# for mosi eval
def eval(model, val_iter, is_save=False, phase='test'):
    model.eval()
    total_pred_list = []
    total_label_list = []

    # Loop over validation iterator
    for i, data in enumerate(val_iter):
        model.set_input(data)       # Unpack and preprocess data
        model.test()                # Run inference
        # Get predictions and labels as 1D torch.Tensor on CPU
        pred = model.pred.detach().cpu()

        label = data['label'].view(-1).cpu()
        total_pred_list.append(pred)
        total_label_list.append(label)

    #print("total labels:", total_label_list)
    #print("total pred:", total_pred_list)


    # Concatenate all batches (still as torch.Tensor)
    total_pred = torch.cat(total_pred_list)
    total_label = torch.cat(total_label_list)


    # Call MetricsTop evaluation (which expects torch.Tensors)
    from metricsTop import MetricsTop

    metrics_evaluator = MetricsTop("regression")
    regression_results = metrics_evaluator.getMetics("MOSI")(total_pred, total_label)
    print("MetricsTop Evaluation:", regression_results)

    # For further metrics calculation using numpy, convert tensors to numpy arrays
    total_pred_np = total_pred.cpu().detach().numpy()
    total_label_np = total_label.cpu().detach().numpy()

    #print("Unique true labels:", np.unique(total_label_np))
    #print("Unique predicted labels:", np.unique(total_pred_np))

    # Example: Calculate additional metrics using numpy
    test_preds_a7 = np.clip(total_pred_np, a_min=-3., a_max=3.)
    test_truth_a7 = np.clip(total_label_np, a_min=-3., a_max=3.)

    mae = np.mean(np.absolute(total_pred_np - total_label_np)).astype(np.float64)
    mult_acc = __multiclass_acc(test_preds_a7, test_truth_a7)

    non_zeros = np.nonzero(total_label_np)[0]
    non_zeros = np.nonzero(total_label_np)[0]
    if non_zeros.size == 0:
        non_zeros_acc2 = 0.0
        non_zeros_f1_score = 0.0
    else:
        non_zeros_binary_truth = (total_label_np[non_zeros] > 0)
        non_zeros_binary_preds = (total_pred_np[non_zeros] > 0)
        non_zeros_acc2 = accuracy_score(non_zeros_binary_preds, non_zeros_binary_truth)
        non_zeros_f1_score = f1_score(non_zeros_binary_truth, non_zeros_binary_preds, average='weighted')

    binary_truth = (total_label_np >= 0)
    binary_preds = (total_pred_np >= 0)
    acc2 = accuracy_score(binary_preds, binary_truth)
    f_score = f1_score(binary_truth, binary_preds, average='weighted')

    acc = round(non_zeros_acc2, 4)
    uar = recall_score(binary_truth, binary_preds, average='macro')
    f1 = round(non_zeros_f1_score, 4)
    cm = confusion_matrix(binary_truth, binary_preds)

    # Save results if requested, making sure to move tensor to CPU and convert to numpy
    if is_save:
        save_dir = model.save_dir
        np.save(os.path.join(save_dir, '{}_pred.npy'.format(phase)), total_pred.cpu().detach().numpy())
        np.save(os.path.join(save_dir, '{}_label.npy'.format(phase)), total_label.cpu().detach().numpy())

    model.train()
    return acc, uar, f1, cm


def clean_chekpoints(expr_name, store_epoch):
    root = os.path.join(opt.checkpoints_dir, expr_name)
    for checkpoint in os.listdir(root):
        if not checkpoint.startswith(str(store_epoch) + '_') and checkpoint.endswith('pth'):
            os.remove(os.path.join(root, checkpoint))


if __name__ == '__main__':

    opt = Options().parse()  # get training options
    logger_path = os.path.join(opt.log_dir, opt.name, str(opt.cvNo))  # get logger path
    if not os.path.exists(logger_path):  # make sure logger path exists
        os.mkdir(logger_path)

    total_cv = 1 if opt.corpus_name == 'MOSI' else 12
    result_recorder = ResultRecorder(os.path.join(opt.log_dir, opt.name, 'result.tsv'),
                                     total_cv=total_cv)  # init result recoreder
    suffix = '_'.join([opt.model, opt.dataset_mode])  # get logger suffix
    logger = get_logger(logger_path, suffix)  # get logger
    if opt.has_test:  # create a dataset given opt.dataset_mode and other options
        dataset, val_dataset, tst_dataset = create_dataset_with_args(opt, set_name=['trn', 'val', 'tst'])
    else:
        dataset, val_dataset = create_dataset_with_args(opt, set_name=['trn', 'val'])

    dataset_size = len(dataset)  # get the number of images in the dataset.
    logger.info('The number of training samples = %d' % dataset_size)
    model = create_model(opt)  # create a model given opt.model and other options
    model.setup(opt)  # regular setup: load and print networks; create schedulers
    total_iters = 0  # the total number of training iterations
    best_eval_acc, best_eval_uar, best_eval_f1 = 0, 0, 0
    best_eval_epoch = -1  # record the best eval epoch

    for epoch in range(opt.epoch_count,
                       opt.niter + opt.niter_decay + 1):  # outer loop for different epochs; we save the model by <epoch_count>, <epoch_count>+<save_latest_freq>
        epoch_start_time = time.time()  # timer for entire epoch
        iter_data_time = time.time()  # timer for data loading per iteration
        epoch_iter = 0  # the number of training iterations in current epoch, reset to 0 every epoch

        for i, data in enumerate(dataset):  # inner loop within one epoch
            iter_start_time = time.time()  # timer for computation per iteration
            total_iters += 1  # opt.batch_size
            epoch_iter += opt.batch_size
            model.set_input(data)  # unpack data from dataset and apply preprocessing
            model.optimize_parameters(epoch)  # calculate loss functions, get gradients, update network weights

            if total_iters % opt.print_freq == 0:  # print training losses and save logging information to the disk
                losses = model.get_current_losses()
                t_comp = (time.time() - iter_start_time) / opt.batch_size
                logger.info('Cur epoch {}'.format(epoch) + ' loss ' +
                            ' '.join(map(lambda x: '{}:{{{}:.4f}}'.format(x, x), model.loss_names)).format(**losses))

            iter_data_time = time.time()
        if epoch % opt.save_epoch_freq == 0:  # cache our model every <save_epoch_freq> epochs
            logger.info('saving the model at the end of epoch %d, iters %d' % (epoch, total_iters))
            model.save_networks('latest')
            model.save_networks(epoch)

        logger.info('End of training epoch %d / %d \t Time Taken: %d sec' % (
        epoch, opt.niter + opt.niter_decay, time.time() - epoch_start_time))
        model.update_learning_rate(logger)  # update learning rates at the end of every epoch.

        # eval val set
        # eval val set  — 분기
        if opt.corpus_name in ['MOSI','MSP']:
            acc, uar, f1, cm = eval(model, val_dataset)
        elif opt.corpus_name == 'IEMOCAP':
            acc, uar, f1, cm = eval_classif(model, val_dataset)
        else:
            raise ValueError(f'corpus name must be IEMOCAP or MSP, but got {opt.corpus_name}')

        logger.info('Val result of epoch %d / %d acc %.4f uar %.4f f1 %.4f' % (
        epoch, opt.niter + opt.niter_decay, acc, uar, f1))
        logger.info('\n{}'.format(cm))

        # show test result for debugging
        if opt.has_test and opt.verbose:
            acc, uar, f1, cm = eval(model, tst_dataset)
            logger.info('Tst result of epoch %d / %d acc %.4f uar %.4f f1 %.4f' % (
            epoch, opt.niter + opt.niter_decay, acc, uar, f1))
            logger.info('\n{}'.format(cm))

        # record epoch with best result
        if opt.corpus_name in ['MOSI', 'IEMOCAP']:
            if uar > best_eval_uar:
                best_eval_epoch = epoch
                best_eval_uar = uar
                best_eval_acc = acc
                best_eval_f1 = f1
            select_metric = 'uar'
            best_metric = best_eval_uar
        elif opt.corpus_name == 'MSP':
            if f1 > best_eval_f1:
                best_eval_epoch = epoch
                best_eval_uar = uar
                best_eval_acc = acc
                best_eval_f1 = f1
            select_metric = 'f1'
            best_metric = best_eval_f1
        else:
            raise ValueError(f'corpus name must be MOSI or MSP or IEMOCAP, but got {opt.corpus_name}')

    # print best eval result
    logger.info('Best eval epoch %d found with %s %f' % (best_eval_epoch, select_metric, best_metric))

    # test
    if opt.has_test:
        logger.info('Loading best model found on val set: epoch-%d' % best_eval_epoch)
        model.load_networks(best_eval_epoch)
        if opt.corpus_name in ['MOSI','MSP']:
            _ = eval(model, val_dataset, is_save=True, phase='val')
        else:  # IEMOCAP
            _ = eval_classif(model, val_dataset, is_save=True, phase='val')
        if opt.corpus_name in ['MOSI','MSP']:
            acc, uar, f1, cm = eval(model, tst_dataset, is_save=False, phase='test')
        else:
            acc, uar, f1, cm = eval_classif(model, tst_dataset, is_save=False, phase='test')
         
        logger.info('Tst result acc %.4f uar %.4f f1 %.4f' % (acc, uar, f1))
        logger.info('\n{}'.format(cm))
        result_recorder.write_result_to_tsv({
            'acc': acc,
            'uar': uar,
            'f1': f1
        }, cvNo=opt.cvNo)
    else:
        result_recorder.write_result_to_tsv({
            'acc': best_eval_acc,
            'uar': best_eval_uar,
            'f1': best_eval_f1
        }, cvNo=opt.cvNo)

    clean_chekpoints(opt.name + '/' + str(opt.cvNo), best_eval_epoch)
