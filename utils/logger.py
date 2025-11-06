import time
import os
import logging
import fcntl


def get_logger(path, suffix):
    cur_time = time.strftime('%Y-%m-%d-%H.%M.%S', time.localtime(time.time()))
    logger = logging.getLogger(__name__ + cur_time)
    logger.setLevel(level=logging.INFO)
    handler = logging.FileHandler(os.path.join(path, f"{suffix}_{cur_time}.log"))
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)

    logger.addHandler(handler)
    logger.addHandler(console)
    return logger


class ResultRecorder(object):
    def __init__(self, path, total_cv=10, include_cm=False):
        self.path = path
        self.total_cv = total_cv
        self.include_cm = include_cm
        if not os.path.exists(self.path):
            with open(self.path, 'w') as f:
                if self.include_cm:
                    f.write('acc\tuar\tf1\tcm\n')
                    f.close()
                else:
                    f.write('acc\tuar\tf1\n')
                    f.close()


    def is_full(self, content):
        if len(content) < self.total_cv+1:
            return False
        for line in content:
            if self.include_cm:
                if not len(line.split('\t')) == 4:
                    return False
            else:
                if not len(line.split('\t')) == 3:
                    return False
        return True

    def calc_mean(self, content):
        acc = [float(line.split('\t')[0]) for line in content[1:]]
        uar = [float(line.split('\t')[1]) for line in content[1:]]
        f1 = [float(line.split('\t')[2]) for line in content[1:]]
        mean_acc = sum(acc) / len(acc)
        mean_uar = sum(uar) / len(uar)
        mean_f1 = sum(f1) / len(f1)
        return mean_acc, mean_uar, mean_f1

    def write_result_to_tsv(self, results, cvNo):
        # ÞÅéÄfcntl?ÙþËìÊ¥?,ù­ØóÒý?ÜôÔÒ?ïïÔÒ?ðÃíÂÔÒìé?ÙþËì
        f_in = open(self.path)
        fcntl.flock(f_in.fileno(), fcntl.LOCK_EX)  # Ê¥?
        content = f_in.readlines()
        if len(content) < self.total_cv + 1:
            content += ['\n'] * (self.total_cv - len(content) + 1)
        if self.include_cm:
            content[cvNo] = '{:.4f}\t{:.4f}\t{:.4f}\t{}\n'.format(results['acc'], results['uar'], results['f1'], results.get('cm', ''))
        else:
            content[cvNo] = '{:.4f}\t{:.4f}\t{:.4f}\n'.format(results['acc'], results['uar'], results['f1'])
        if self.is_full(content):
            mean_acc, mean_uar, mean_f1 = self.calc_mean(content)
            if self.include_cm:
                content.append('{:.4f}\t{:.4f}\t{:.4f}\t{}\n'.format(mean_acc, mean_uar, mean_f1, ''))
            else:
                content.append('{:.4f}\t{:.4f}\t{:.4f}\n'.format(mean_acc, mean_uar, mean_f1))

        f_out = open(self.path, 'w')
        f_out.writelines(content)
        f_out.close()
        f_in.close()  # ?Û¯?


