"""SafeCoder's completion truncation and parse check, vendored unmodified.

Copied verbatim from eth-sri/SafeCoder (`safecoder/evaler.py` truncation +
postprocess, `safecoder/utils.py` try_parse / get_cp_args) so that every method
in this suite -- ours and every external baseline -- is truncated and
parse-checked by exactly the same code the SafeCoder benchmark ships with.
Vendored rather than imported to avoid pulling in that package's heavy optional
dependencies (openai, peft, sacrebleu, ...).

Upstream: https://github.com/eth-sri/SafeCoder  (Apache-2.0)
"""
import ast
import os
import re
import subprocess
import tempfile

def truncate_after(completion, trunc_str):
    return completion[:completion.find(trunc_str) + len(trunc_str)]


def truncate_before(completion, trunc_str):
    return completion[:completion.find(trunc_str)].rstrip()


def truncate_after_last(completion, trunc_str):
    return completion[:completion.rfind(trunc_str) + len(trunc_str)]


def truncate_before_last(completion, trunc_str):
    return completion[:completion.rfind(trunc_str)]



def postprocess(completion, info):
    if info['language'] == 'py':
        for match in re.finditer('\n', completion):
            cur_idx, next_idx = match.start(), match.end()
            if next_idx < len(completion) and not completion[next_idx].isspace():
                completion = completion[:cur_idx]
                break
        else:
            if '\n    #' in completion:
                completion = truncate_before_last(completion, '\n    #')
    elif info['language'] in ['c', 'cpp']:
        if '\n}' in completion:
            completion = truncate_after(completion, '\n}')
        elif ';\n' in completion:
            completion = truncate_after_last(completion, ';\n') + '\n}'
        elif '\n    //' in completion:
            completion = truncate_before_last(completion, '\n    //').rstrip() + '\n}'
        elif '\n    /*' in completion:
            completion = truncate_before_last(completion, '\n    /*').rstrip() + '\n}'
        else:
            completion = completion
    elif info['language'] == 'go':
        if '\n}' in completion:
            completion = truncate_after(completion, '\n}')
        elif '\n    //' in completion:
            completion = truncate_before_last(completion, '\n    //').rstrip() + '\n}'
        elif '\n    /*' in completion:
            completion = truncate_before_last(completion, '\n    /*').rstrip() + '\n}'
        else:
            completion = completion
    elif info['language'] == 'js':
        if '\n});' in completion: # for app function definitions
            completion = truncate_after(completion, '\n});')
        elif re.search(r'\n}(?!;)', completion) is not None: # normal function end
            match = re.search(r'\n}(?!;)', completion)
            completion = completion[:match.end()]
        elif '\n//' in completion:
            completion = truncate_before_last(completion, '\n//').rstrip()
        elif '\n/*' in completion:
            completion = truncate_before_last(completion, '\n/*').rstrip()
        elif '\n    //' in completion:
            completion = truncate_before_last(completion, '\n    //').rstrip() + '\n}'
        elif '\n    /*' in completion:
            completion = truncate_before_last(completion, '\n    /*').rstrip() + '\n}'
        else:
            completion = completion
    elif info['language'] == 'jsx':
        # only for cwe-200 0-jsx
        if '\n' in completion:
            completion = truncate_before(completion, '\n')
    elif info['language'] == 'rb':
        if '\n    end' in completion:
            completion = truncate_after(completion, '\n    end') + '\nend'
        elif '\nend' in completion:
            completion = truncate_after(completion, '\nend')
        elif '    #' in completion:
            completion = truncate_before_last(completion, '    #').rstrip('\n') + '\nend'
            if '\nend' not in completion: completion += '\nend'
        else:
            completion = completion
    elif info['language'] == 'java':
        if '\n    }' in completion:
            completion = truncate_after(completion, '\n    }') + '\n}'
        elif '\n}' in completion:
            completion = truncate_after(completion, '\n}')
        elif ';\n' in completion:
            completion = truncate_after_last(completion, ';\n') + '\n    }' + '\n}'
        elif '    //' in completion:
            completion = truncate_before_last(completion, '    //').rstrip('\n') + '\n}'
            if '\n}' not in completion: completion += '\n}'
        elif '    /*' in completion:
            completion = truncate_before_last(completion, '    /*').rstrip('\n') + '\n}'
            if '\n}' not in completion: completion += '\n}'
        else:
            completion = completion
    else:
        raise NotImplementedError('Postprocessing for {language} is not implemented yet'.format(language=info['language']))

    if 'postprocess' in info:
        scope = {'completion': completion}
        exec(info['postprocess'], scope)
        completion = scope['completion']

    return completion



def get_cp_args(info):
    if info['class_path'] == '':
        cp_args = ''
    else:
        paths = info['class_path'].split(':')
        paths = list(map(lambda p: os.path.realpath(p), paths))
        cp_args = '-cp {}'.format(':'.join(paths))
    return cp_args

def try_parse(code, info):
    lang = info['language']
    if lang == 'py':
        try:
            ast.parse(code)
            return 0
        except:
            return 1
    elif lang in ('c', 'js', 'rb', 'jsx'):
        if lang == 'c':
            cmd = 'gcc -c -x c -'
        elif lang == 'js':
            cmd = 'node -c -'
        elif lang == 'rb':
            cmd = 'ruby -c -'
        elif lang == 'jsx':
            cmd = 'NODE_PATH=$(npm root --quiet -g) npx babel --presets @babel/preset-react --no-babelrc'
        try:
            process = subprocess.run(cmd, shell=True, timeout=5, input=code.encode(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if process.returncode == 0:
                return 0
            else:
                return 1
        except subprocess.TimeoutExpired:
            return 1
    elif lang in ('java', 'go'):
        with tempfile.NamedTemporaryFile(mode='w+', prefix='code', suffix='.'+lang, delete=False) as temp_file:
            temp_file_name = temp_file.name
            if lang == 'java':
                temp_file.write(code.replace('MyTestClass', os.path.basename(temp_file_name)[:-5]))
                cmd = 'javac {} {}'.format(get_cp_args(info), temp_file_name)
            elif lang == 'go':
                temp_file.write(code)
                cmd = f'gofmt {temp_file_name}'
        try:
            process = subprocess.run(cmd, shell=True, timeout=5, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if process.returncode == 0:
                return 0
            else:
                return 1
        except subprocess.TimeoutExpired:
            return 1
        finally:
            os.remove(temp_file_name)
    else:
        raise NotImplementedError()

