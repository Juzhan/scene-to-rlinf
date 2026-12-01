"""Project entry: scene.yaml, policy.py, task.py."""
from shared.assembly.project import Project
project = Project(__file__, __name__, task_id='go2_reach/Workspace-Planner-Executor-v0', model_type='go2_reach__planner_executor_policy')
register = project.register
check = project.check
