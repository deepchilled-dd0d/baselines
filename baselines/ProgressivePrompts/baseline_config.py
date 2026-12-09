"""Evidence-backed configuration inventory, not an executable training configuration.

None means unresolved. Published settings and observed repository values are
separate; do not merge them implicitly. No upstream code has been downloaded.
See PAPER_SUMMARY.md and the shared evaluation protocol before using this record.
"""

CONFIG = {'method': 'ProgressivePrompts',
 'survey_rows': [1],
 'provenance': {'repository': 'https://github.com/arazd/ProgressivePrompts',
                'review_date': '2026-11-29',
                'commit': None,
                'code_present': False,
                'source_status': 'Web inspection, mutable branch; acquisition blocked'},
 'sources': {'paper': {'url': 'https://arxiv.org/html/2301.12314',
                       'location': 'Sections 3–5; Appendix A.4, Table 7'},
             'repository': {'url': 'https://github.com/arazd/ProgressivePrompts',
                            'location': 'README.md'},
             'code': {'url': 'https://github.com/arazd/ProgressivePrompts/blob/main/README.md',
                      'location': 'README.md'},
             'additional_code': []},
 'published': {'backbone': 'T5-large',
               'optimizer': 'Adam',
               'batch_size': 8,
               'epochs': 10,
               'learning_rate': 0.3,
               'prompt_length': 50,
               'long_sequence_prompt_length': 10,
               'checkpoint_selection': 'Best validation prompt'},
 'repository_observed': {'example_prompt_length': 10,
                         'example_epochs': 10,
                         'example_learning_rate': 0.3,
                         'example_tasks': ['imdb', 'cb', 'sst2', 'dbpedia_14'],
                         'select_k_per_class': 1000},
 'proposed_evaluation': {'protocol': '../../docs/evaluation_strategy.md',
                         'overrides_applied': False,
                         'seeds': [17, 42, 1234]},
 'environment': {'dependencies': 'Python 3.8.5; torch 1.10.0; transformers 4.20.0; datasets 2.3.2',
                 'hardware_report': 'Not resolved for selected T5 profile'},
 'launch_command_template': 'cd T5_codebase && python train_t5_cl.py --task_list imdb cb sst2 '
                            'dbpedia_14 --select_k_per_class 1000 --lr 0.3 --num_epochs 10 '
                            '--freeze_weights 1 --prefix_len 10 --model_name t5-large --early_stopping '
                            '1 --save_name pilot --save_dir <OUTPUT>',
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
 'discrepancies_and_limitations': ['README example uses 10 prompt tokens; standard paper profile uses '
                                   '50.',
                                   'Long-sequence low-data variants use 150/300 epochs for 200/20 '
                                   'samples; do not apply the 10-epoch profile universally.']}
