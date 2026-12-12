import argparse,gzip,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from seek.policy.snapshot_io import load_snapshot
from seek.policy.plan_memory import migrate_memory


def main():
    parser=argparse.ArgumentParser(description='Migrate a SEEK snapshot')
    parser.add_argument('source',type=Path);parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    result=migrate_memory(load_snapshot(args.source))

    opener = gzip.open if args.destination.suffix == '.gz' else open
    with opener(args.destination, 'xt', encoding='utf-8') as output:
        json.dump(result,output,ensure_ascii=False,allow_nan=False,indent=2)
        output.write('\n')
    print('Evidence retained. Compatible programs retain their interface; older sources require explicit review. Scene intents start empty.')


if __name__=='__main__':main()
