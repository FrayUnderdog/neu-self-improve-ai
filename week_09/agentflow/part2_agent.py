import json
import re

from part2_task import RULES

PLANNER = RULES + '''
You are the Planner. Choose the next useful sub-goal to solve this logic puzzle.
REASON: derive a consequence or enumerate possible assignments.
CHECK: independently check a candidate against all statements, including counterexamples.
Return exactly one line: REASON: <specific sub-goal> or CHECK: <specific sub-goal>.
Do not simply repeat the question or give the final label. Use previous memory.'''
REASON = RULES + '\nYou are the Executor. Solve the current sub-goal. Use only the puzzle and memory. Enumerate plausible assignments when helpful. Be concise.'
CHECK = RULES + '\nYou are a frozen reasoning-based checking tool. Independently test the current candidate or sub-goal against all statements. Look for counterexamples and unsupported deductions. Do not assume previous reasoning is correct. Be concise.'
VERIFY = RULES + '\nYou are the Verifier. Is the memory sufficient to determine the label reliably? Return exactly STOP or CONTINUE. If reasoning has unresolved contradictions, CONTINUE.'
FINAL = RULES + '\nReturn exactly one label: Entailment, Contradiction, or Unknown. No explanation. Use the puzzle and memory.'
DIRECT = RULES + '\nSolve this puzzle and return exactly one label: Entailment, Contradiction, or Unknown. No explanation.'


def context(question,memory):
    return f'Question:\n{question}\n\nMemory:\n'+json.dumps(memory,ensure_ascii=False)


class LogicAgent:
    def __init__(self, generate, search=None, max_turns=3):
        self.generate=generate
        self.max_turns=max_turns

    def solve(self, question, sample=False):
        memory, actions = [], []
        for turn in range(self.max_turns):
            plan=self.generate(system=PLANNER,content=context(question,memory),role='planner',max_tokens=96,sample=sample)
            actions.append(plan)
            match=re.fullmatch(r'(REASON|CHECK)\s*:\s*(.+)',plan['text'].strip(),re.I|re.S)
            tool,goal=(match.group(1).upper(),match.group(2).strip()) if match else (None,'')
            if tool:
                result=self.generate(system=REASON if tool=='REASON' else CHECK,
                    content=context(question,memory)+'\nCurrent sub-goal: '+goal,role='executor',max_tokens=192)['text']
            else:
                result='Invalid planner output. Select REASON or CHECK with a specific sub-goal.'
            row=dict(turn=turn+1,plan=plan['text'],tool=tool,subgoal=goal,result=result)
            memory.append(row)
            decision=self.generate(system=VERIFY,content=context(question,memory),role='verifier',max_tokens=16)['text'].strip().upper()
            row['verification']='STOP' if decision=='STOP' else 'CONTINUE'
            if decision=='STOP':
                break
        answer=self.generate(system=FINAL,content=context(question,memory),role='generator',max_tokens=32)['text']
        return dict(answer=answer.strip(),trace=memory,planner_actions=actions,turns=len(memory),
                    check_count=sum(r['tool']=='CHECK' for r in memory))
