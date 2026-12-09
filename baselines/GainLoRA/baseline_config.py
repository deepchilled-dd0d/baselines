"""Evidence-backed configuration inventory, not an executable training configuration.

None means unresolved. Published settings and observed repository values are
separate; do not merge them implicitly. No upstream code has been downloaded.
See PAPER_SUMMARY.md and the shared evaluation protocol before using this record.
"""

CONFIG = {'method': 'GainLoRA',
 'survey_rows': [9, 11],
 'provenance': {'repository': 'https://github.com/liangyanshuo/gainlora',
                'review_date': '2026-11-29',
                'commit': None,
                'code_present': False,
                'source_status': 'Web inspection, mutable branch; acquisition blocked'},
 'sources': {'paper': {'url': 'https://arxiv.org/html/2505.15424v2',
                       'location': 'Sections 3–4; Appendix B.2'},
             'repository': {'url': 'https://github.com/liangyanshuo/gainlora', 'location': 'README.md'},
             'code': {'url': 'https://github.com/liangyanshuo/gainlora/blob/master/README.md',
                      'location': 'README.md'},
             'additional_code': []},
 'published': {'backbone': 'T5-large',
               'optimizer': 'AdamW',
               'global_batch_size': 32,
               'learning_rate': 0.0003,
               'epochs': 100,
               'rank_superni': 4,
               'rank_long': 8,
               'lora_target_modules': ['q', 'v'],
               'llama_learning_rate': 5e-05,
               'llama_epochs': 50,
               'hardware': 'Single RTX A6000 for T5 with accumulation'},
 'repository_observed': {'scope': 'README commands only; launcher content unavailable through web',
                         'variant': 'GainLoRA (O-LoRA)'},
 'proposed_evaluation': {'protocol': '../../docs/evaluation_strategy.md',
                         'overrides_applied': False,
                         'seeds': [17, 42, 1234]},
 'environment': {'dependencies': 'Python 3.10.12; torch 2.1.0; transformers 4.30.2; datasets 2.14.6; '
                                 'deepspeed 0.11.2; accelerate 0.24.1 (README)',
                 'hardware_report': 'Paper: single A6000 for T5; larger models distributed'},
 'launch_command_template': 'bash gen_script_superni_order1_t5_gainlora_olora.sh <GPU_ID> '
                            '<T5_LARGE_PATH>',
 'launch_status': 'NOT VALIDATED; code acquisition and path configuration required',
 'unresolved_fields': ['precision',
                       'seed_set',
                       'optimizer_betas',
                       'optimizer_epsilon',
                       'tokenizer_revision',
                       'model_revision',
                       'dataset_revision',
                       'split_hashes',
                       'effective_optimizer_after_deepspeed_overrides',
                       'lora_rank_if_not_above',
                       'target_modules_if_not_above',
                       'weight_decay_if_not_above',
                       'generation_if_not_above',
                       'all_order_specific_configs'],
 'discrepancies_and_limitations': ['Survey arXiv 2606.03979v2 is unrelated; use 2505.15424v2 and '
                                   'NeurIPS record.',
                                   'Repository README acknowledges previous identical validation/test '
                                   'splits and a later correction. Independently audit downloaded '
                                   'splits.',
                                   'Published 100-epoch T5 schedule differs greatly from O-LoRA and '
                                   'GORP.',
                                   'Default branch observed as master; scripts were not retrievable '
                                   'through web.']}
