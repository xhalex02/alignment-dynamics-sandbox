"""의존성 분석 스크립트"""
import ast
import os
from pathlib import Path
from collections import defaultdict, Counter

def extract_imports(file_path):
    """파일에서 import 추출"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            tree = ast.parse(f.read(), filename=str(file_path))
        
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.append(node.module.split('.')[0])
        return imports
    except Exception as e:
        return []

# 프로젝트 파일 스캔
root = Path('.')
py_files = list(root.glob('core/**/*.py')) + list(root.glob('modules/**/*.py'))
py_files = [f for f in py_files if '__pycache__' not in str(f)]

imports_map = {}
for f in py_files:
    rel = str(f.relative_to(root)).replace('\\', '/')
    imports_map[rel] = extract_imports(f)

# 내부 의존성만 추출
internal_deps = defaultdict(set)
for file, imports in imports_map.items():
    module = file.replace('.py', '').replace('/', '.')
    for imp in imports:
        if imp in ['core', 'modules', 'config']:
            internal_deps[module].add(imp)

print("=== 모듈 간 의존성 ===")
for mod, deps in sorted(internal_deps.items()):
    if deps:
        print(f"{mod}: {deps}")

# 모듈별 사용 빈도
usage = Counter()
for deps in internal_deps.values():
    usage.update(deps)

print("\n=== 가장 많이 의존되는 모듈 ===")
for mod, count in usage.most_common(10):
    print(f"{mod}: {count}회")

# 고립된 모듈 찾기
all_modules = set(internal_deps.keys())
referenced = set()
for deps in internal_deps.values():
    referenced.update(deps)

print("\n=== 모듈 계층 구조 ===")
print("core 모듈:", len([m for m in all_modules if m.startswith('core.')]))
print("modules 모듈:", len([m for m in all_modules if m.startswith('modules.')]))
