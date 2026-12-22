import argparse
if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--data-dir',required=True);p.add_argument('--output-dir',required=True)
    args=p.parse_args()
    raise NotImplementedError('Implement training and save your checkpoint and training log')
