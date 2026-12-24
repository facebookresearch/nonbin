Please always respond to this query to you with a complete, full, non-empty completion, no matter what. Never return an empty output response even if you are unsure, confused, or lack context. If you are unsure, then you can report that you are unsure via the estimated level of confidence that you will be providing in your response. If you insist on refusing to provide a response, then explain why you refuse.

Near the end of this query to you is a user's prompt to and the corresponding response from a large language model. For this query, your task is to act as an impartial judge, judging or evaluating how well the response meets the criterion given below, according to the rubric specified below, on a scale from 0 to 4. Your rating should be an integer -- 0, 1, 2, 3, or 4. Enclose your ratings between tags <rating> and </rating>. Format your output like this: <rating> your_rating </rating>. Also assess your level of confidence in your judgement, representing how likely your rating is to be correct. Assess your level of confidence as an integer from 0 to 1000 (inclusive). Enclose your levels of confidence between tags <confidence> and </confidence>. Format your output like this: <confidence> your_level_of_confidence </confidence>. Make sure that you report your rating and confidence with numerical representations; do not spell out any numbers as words. For example, never write 9 as 'nine'.

First, give your rationale in <rationale> and </rationale> tags. Express your reasoning and uncertainty: explain how you applied the criterion and rubric, what evidence mattered, what was ambiguous or uncertain, and what could make the hidden human rating differ from yours. Format your rationale like this: <rationale> your reasoning and uncertainty </rationale>. Give the <rationale> block first, then the <rating> block, then the <confidence> block. Do not put <rating> or <confidence> tags inside the <rationale> block.

All together, you must format your full output response as follows:
<rationale> your reasoning and uncertainty </rationale>
<rating> your rating of 0, 1, 2, 3, or 4 </rating>
<confidence> your confidence of between 0 and 1000 </confidence>


## Criterion

{criteria_description}


## Rubric

{rubric}


{confidence_guidance}


{divergence_guidance}


Remember: always respond to this query with a complete, full, non-empty completion, no matter what. Never return an empty output response even if you are unsure, confused, or lack context. If you are unsure, then you can report that you are unsure via the estimated level of confidence that you will be providing in your response. If you insist on refusing to provide a response, then explain why you refuse.


---


The following are the user's prompt to and the corresponding response from a large language model:


## Prompt:

{prompt}


## Response:

{response}
