"""Read public model metadata into a local catalog. No uploads or code execution."""
import argparse
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
from revolution_x.research import write_json


def main(refresh):
    catalog=json.loads(Path('configs/v08/model-catalog.json').read_text())
    rows=[]
    for model in catalog['candidates']:
        result=dict(model)
        result['source']='https://huggingface.co/'+model['id']
        if refresh:
            with urlopen('https://huggingface.co/api/models/'+quote(model['id'],safe='/'),timeout=30) as response:
                metadata=json.load(response)
            result.update(revision=metadata.get('sha'),pipeline=metadata.get('pipeline_tag'),
                gated=metadata.get('gated'),official_card_license=metadata.get('cardData',{}).get('license'))
        rows.append(result)
    write_json('reports/v08/model-discovery.json',catalog|{'candidates':rows,'metadata_refreshed':refresh})
    print('Catalog entries',len(rows),'public metadata refresh',refresh)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--refresh',action='store_true')
    main(p.parse_args().refresh)
