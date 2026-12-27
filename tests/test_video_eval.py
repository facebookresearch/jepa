# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from evals.video_classification_frozen import eval as video_eval


class TestVideoEvaluation(unittest.TestCase):
    @patch.object(video_eval.mp, 'set_start_method', Mock())
    @patch.object(video_eval.torch.cuda, 'is_available', return_value=False)
    def test_frame_step_for_both_loaders(self, _):
        cases = [
            ({'frame_step': 2}, {}, 2),
            ({'frame_step': 2}, {'frame_step': 3}, 2),
            ({}, {'frame_step': 3}, 3),
            ({}, {}, 4),
        ]
        with TemporaryDirectory() as tmp:
            for data, pretrain, expected in cases:
                with self.subTest(data=data, pretrain=pretrain):
                    config = {
                        'data': dict(data, num_classes=2),
                        'pretrain': dict(pretrain, folder=tmp, checkpoint='x'),
                        'optimization': {},
                    }
                    # Stop at the validation loader, before optimization.
                    loader = Mock(side_effect=[[], StopIteration])
                    encoder = Mock(embed_dim=8, num_heads=1)
                    with patch.multiple(
                        video_eval,
                        init_distributed=Mock(return_value=(1, 0)),
                        init_model=Mock(return_value=encoder),
                        make_dataloader=loader,
                    ), self.assertRaises(StopIteration):
                        video_eval.main(config)
                    calls = loader.call_args_list
                    steps = [call.kwargs['frame_step'] for call in calls]
                    self.assertEqual(steps, [expected, expected])
