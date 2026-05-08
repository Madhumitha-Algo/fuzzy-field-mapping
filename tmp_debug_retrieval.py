from src.preprocessing import _load_dataset, build_unique_sap_queries
from src.variants import build_sbti_variant_table
from src.indexing import build_bm25_index
from src.retrieval import bm25_search, _tokenize

sap_df = _load_dataset('sap')
sbti_df = _load_dataset('sbti')
print('SAP rows', len(sap_df), 'SBTI rows', len(sbti_df))
unique_query_df, sap_query_map = build_unique_sap_queries(sap_df)
print('unique_query_df rows', len(unique_query_df), 'sap_query_map rows', len(sap_query_map))
print(unique_query_df.head())
variant_df = build_sbti_variant_table(sbti_df)
print('variant_df count', len(variant_df))
print('sample tokenization', _tokenize('stora enso international oy'))
print('sample BM25 search for "stora enso"')
if len(variant_df) > 0:
    bm25, rows = build_bm25_index(variant_df)
    print(bm25_search('stora enso', bm25, rows, 5))
