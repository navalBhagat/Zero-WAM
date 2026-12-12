#!/usr/bin/env python3
"""Initialize RoboTwin's object-scale arm at setup; default is a read-only preview."""
import argparse
import ast
import datetime
import hashlib
import json
from pathlib import Path

OLD = '    def setup_demo(self, **kwags):\n        super()._init_task_env_(**kwags)\n'
NEW = OLD + '        # Success checks must also work without expert play_once().\n        self.arm_tag = ArmTag("right" if self.object.get_pose().p[0] > 0 else "left")\n'
EXPERT = 'self.arm_tag = ArmTag("right" if self.object.get_pose().p[0] > 0 else "left")'


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def transform(source):
    tree = ast.parse(source)
    task = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'place_object_scale')
    methods = {n.name: n for n in task.body if isinstance(n, ast.FunctionDef)}
    if EXPERT not in ast.get_source_segment(source, methods['play_once']):
        raise ValueError('Unrecognized expert arm selection; refusing to guess')
    success = ast.dump(methods['check_success'])
    if NEW in source:
        return source
    if source.count(OLD) != 1:
        raise ValueError('Unrecognized setup_demo; refusing to patch')
    setup = methods['setup_demo']
    if len(setup.body) != 1:
        raise ValueError('setup_demo has unexpected extra statements')
    result = source.replace(OLD, NEW, 1)
    updated = ast.parse(result)
    cls = next(n for n in updated.body if isinstance(n, ast.ClassDef) and n.name == task.name)
    check = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'check_success')
    assert ast.dump(check) == success, 'Success criterion changed'
    compile(result, '<patched place_object_scale>', 'exec')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--robotwin-root', type=Path, required=True)
    p.add_argument('--apply', action='store_true')
    a = p.parse_args()
    target = a.robotwin_root.resolve() / 'envs/place_object_scale.py'
    source = target.read_text()
    updated = transform(source)
    if updated == source:
        print('Already patched:', target)
        return
    print('Target:', target)
    print('Adds after super()._init_task_env_(**kwags):')
    print('    ' + EXPERT)
    print('check_success() is unchanged. Before SHA256:', digest(source))
    if not a.apply:
        print('Preview only. Add --apply after campaign jobs have stopped.')
        return
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    backup = target.with_name(target.name + '.before-arm-setup-' + stamp)
    with backup.open('x') as stream:
        stream.write(source)
    target.write_text(updated)
    receipt = target.with_name(target.name + '.arm-setup-' + stamp + '.json')
    receipt.write_text(json.dumps(dict(target=str(target), backup=str(backup),
        before_sha256=digest(source), after_sha256=digest(updated),
        reason='Initialize arm selection on every setup without requiring expert execution',
        success_criterion_changed=False), indent=2) + '\n')
    print('Patched. Backup:', backup)
    print('Provenance:', receipt)
    print('External RoboTwin change: retain this receipt with evaluation results.')


if __name__ == '__main__':
    main()
