import copy
import json
import tempfile
import unittest
import wave
from pathlib import Path

from app.exam_pipeline import InputError, compose, file_hash, make_plan, parse_manuscript


class ExamPipelineTests(unittest.TestCase):
    def setUp(self):
        self.text = '部分：一\n提示：现在开始。\n题号：1\n男：你好。\n女：再见。'
        self.doc = parse_manuscript(self.text)
        self.template = {'sections': {'一': {'question_repeats': 2, 'turn_gap_ms': 100,
                           'repeat_gap_ms': 200, 'question_gap_ms': 300, 'prompt_gap_ms': 400}}}
        self.voices = {'男': 'a', '女': 'b', '旁白': 'c'}
        self.model = {'name': 'fixture', 'revision': 'fixed-test-version'}
        self.plan = make_plan(self.doc, self.template, self.voices, self.model)

    def test_prompt_once_and_question_audio_reused(self):
        audio = [x for x in self.plan['timeline'] if x['type'] == 'audio']
        self.assertEqual([x['kind'] for x in audio], ['prompt'] + ['question'] * 4)
        self.assertEqual([x['key'] for x in audio[1:3]], [x['key'] for x in audio[3:]])
        self.assertEqual(len(self.plan['segments']), 3)

    def test_local_edit_invalidates_all_repeated_references_only(self):
        changed = make_plan(parse_manuscript(self.text.replace('你好。', '您好。')),
                            self.template, self.voices, self.model)
        old = {x['key'] for x in self.plan['segments']}
        new = {x['key'] for x in changed['segments']}
        self.assertEqual(len(old & new), 2)
        new_key = (new - old).pop()
        self.assertEqual(sum(x.get('key') == new_key for x in changed['timeline']), 2)

    def test_voice_and_parameter_changes_invalidate_cache(self):
        voices = {**self.voices, '男': 'new-voice'}
        changed = make_plan(self.doc, self.template, voices, self.model)
        self.assertEqual(len({x['key'] for x in self.plan['segments']} &
                             {x['key'] for x in changed['segments']}), 2)
        controlled = make_plan(self.doc, self.template, self.voices, self.model,
                               {'一/1/1': {'seed': 29}})
        self.assertNotEqual(controlled['plan_sha256'], self.plan['plan_sha256'])

    def test_invalid_manuscripts_and_template_rejected(self):
        for text in ['', '男：你好', '部分：一\n题号：1', self.text + '\n无标记文本',
                     self.text + '\n题号：1\n男：重复']:
            with self.subTest(text=text), self.assertRaises(InputError):
                parse_manuscript(text)
        bad = copy.deepcopy(self.template)
        bad['sections']['一']['question_repeats'] = True
        with self.assertRaises(InputError):
            make_plan(self.doc, bad, self.voices, self.model)

    def test_template_controls_section_order(self):
        doc = parse_manuscript(self.text + '\n部分：二\n题号：2\n旁白：第二部分。')
        template = {'section_order': ['二', '一'], 'sections': {'一': {}, '二': {}}}
        plan = make_plan(doc, template, self.voices, self.model)
        self.assertTrue(plan['timeline'][0]['location'].startswith('二/'))
        template['section_order'] = ['一', '一']
        with self.assertRaises(InputError):
            make_plan(doc, template, self.voices, self.model)

    def test_composition_frames_order_and_no_partial_export(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            index = {}
            for i, segment in enumerate(self.plan['segments']):
                path = root / f'{i}.wav'
                with wave.open(str(path), 'wb') as w:
                    w.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
                    w.writeframes((i + 1).to_bytes(2, 'little', signed=True) * 480)
                index[segment['key']] = {'path': str(path), 'sha256': file_hash(path),
                                         'request': segment['request']}
            output = root / 'exam.wav'
            receipt = compose(self.plan, index, output)
            # Five 10ms audio occurrences; 400+100+200+100+300ms template silence.
            self.assertEqual(receipt['frames'], 55200)
            with wave.open(str(output), 'rb') as w:
                self.assertEqual(w.getnframes(), receipt['frames'])
                self.assertEqual(w.readframes(1), b'\x01\x00')
                w.setpos(480 + 19200)
                self.assertEqual(w.readframes(1), b'\x02\x00')
            missing = dict(index)
            del missing[next(iter(missing))]
            with self.assertRaises(InputError):
                compose(self.plan, missing, root / 'missing.wav')
            self.assertFalse((root / 'missing.wav').exists())
            wrong = copy.deepcopy(index)
            wrong[next(iter(wrong))]['request']['text'] = '错误文本'
            with self.assertRaises(InputError):
                compose(self.plan, wrong, root / 'wrong.wav')
            altered = copy.deepcopy(self.plan)
            altered['timeline'].pop()
            with self.assertRaises(InputError):
                compose(altered, index, root / 'altered.wav')


if __name__ == '__main__':
    unittest.main()
