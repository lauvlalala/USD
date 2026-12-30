import torch


class SelfDistillationDataCollator:
    """Data collator for aligned-prompt On-Policy Self-Distillation (USD).

    Constructs aligned unprivileged (student / q_0) and privileged (q_full)
    prompts under the same thinking-mode chat template so that initial
    student-to-reference divergence KL(p_theta || q_0) is identically zero.
    """

    def __init__(
        self,
        tokenizer,
        max_length: int = 20000,
        student_thinking: bool = True,
        teacher_thinking: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.student_thinking = student_thinking
        self.teacher_thinking = teacher_thinking
        self.tokenizer.padding_side = "left"

    def _apply_template(self, user_message: str, enable_thinking: bool) -> str:
        messages = [{"role": "user", "content": user_message}]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def __call__(self, features):
        student_prompts = []
        teacher_prompts = []

        for feature in features:
            problem = feature["problem"]
            solution = feature["solution"]

            student_msg = (
                f"Problem: {problem}\n\n"
                "Please reason step by step, and put your final answer within \\boxed{}."
            )
            teacher_msg = (
                f"Problem: {problem}\n\n"
                "Here is a reference solution to this problem:\n"
                f"=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n\n"
                "Please reason step by step, and put your final answer within \\boxed{}."
            )

            student_prompts.append(self._apply_template(student_msg, self.student_thinking))
            teacher_prompts.append(self._apply_template(teacher_msg, self.teacher_thinking))

        student_no_pad = self.tokenizer(
            student_prompts, padding=False, truncation=True, max_length=self.max_length
        )
        student_lens = [len(ids) for ids in student_no_pad["input_ids"]]
        max_student_len = max(student_lens)

        student_enc = self.tokenizer(
            student_prompts,
            padding="max_length",
            truncation=True,
            max_length=max_student_len,
            return_tensors="pt",
        )

        teacher_no_pad = self.tokenizer(
            teacher_prompts, padding=False, truncation=True, max_length=self.max_length
        )
        teacher_lens = [len(ids) for ids in teacher_no_pad["input_ids"]]
        max_teacher_len = max(teacher_lens)

        teacher_enc = self.tokenizer(
            teacher_prompts,
            padding="max_length",
            truncation=True,
            max_length=max_teacher_len,
            return_tensors="pt",
        )

        return {
            "student_prompts": student_enc["input_ids"],
            "student_prompt_attention_mask": student_enc["attention_mask"],
            "student_prompt_length": max_student_len,
            "student_prompt_lengths_per_example": torch.tensor(student_lens),
            "teacher_prompts": teacher_enc["input_ids"],
            "teacher_prompt_attention_mask": teacher_enc["attention_mask"],
            "teacher_prompt_length": max_teacher_len,
            "teacher_prompt_lengths_per_example": torch.tensor(teacher_lens),
        }
