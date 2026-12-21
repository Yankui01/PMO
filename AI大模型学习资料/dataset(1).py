
import json

import torch
from torch.utils.data import Dataset, DataLoader


class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(data_path)

    def load_data(self, path):
        samples = []

        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                # 假设每行是json结构的数据
                data = json.loads(line.strip())
                samples.append(data)

        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        sample = self.samples[index]

        # 这里才是核心的代码逻辑
        # 就是我们需要准备 Y 是 X 的下一个词

        # 构建输入文本
        encoding = self.tokenizer(
            # 假设每行是json结构的数据,并且其中有text字段
            str(sample['text']), # 对谁分词
            max_length=self.max_length, # 如果分词的数量大于max值，剪切
            padding='max_length', # 如果不过就 padding，填入空格
            truncation=True,
            return_tensors='pt'
        )
        input_ids = encoding.input_ids.squeeze()
        # loss_mask 顾名思义就是在计算 loss 的时候哪些时刻对应的输出是我们不关心的，是需要被mask掉
        loss_mask = (input_ids != self.tokenizer.pad_token_id)  

        # 如果我们的一条样本是 <start> i love u <end>
        # X 是 <start> i love u
        X = torch.tensor(input_ids[:-1], dtype=torch.long)
        # Y 是 i love u <end>
        Y = torch.tensor(input_ids[1:], dtype=torch.long)
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.long)
        return X, Y, loss_mask


class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(jsonl_path)
        self.bos_id = tokenizer('<|im_start|>assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer('<|im_end|>', add_special_tokens=False).input_ids

    def load_data(self, path):
        samples = []

        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                # 假设每行是json结构的数据
                data = json.loads(line.strip())
                samples.append(data)

        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def _create_chat_prompt(self, conversations):
        # 构建复合聊天格式的对话
        messages = []
        for i, turn in enumerate(conversations):
            role = 'user' if i%2==0 else 'assistant'
            messages.append({"role": role, "content": turn['content']})
        
        # apply_chat_template() 它会加上一些特殊符号 
        # 会返回一个长的字符串，里面带着 Question 和 Answer
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

    def _generate_loss_mask(self, input_ids):
        # 哪些地方是我们计算loss所关心的地方呢？
        # 其实就是 assistant 角色给出的 content 内容才是需要去计算 loss 的！
        loss_mask = [0] * len(input_ids)
        i = 0
        # 试图把提示词每个位置进行遍历
        while i < len(input_ids):
            # 看一下提示词第几个token是bos token，它的索引就是 Start
            if input_ids[i: i+len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id) # 找到开始的那一时刻
                end = start
                # 找到结束的那一时刻
                while end < len(input_ids):
                    if input_ids[end: end+len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                # 把我们关心下需要去计算loss的时刻设置为1
                for j in range(start + 1, min(end + len(self.eos_id) + 1, self.max_length)):
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask


    def __getitem__(self, index):
        sample = self.samples[index]
        # 构建对话提示prompt
        prompt = self._create_chat_prompt(sample['conversations'])
        # 分词和截断
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        # padding填充
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))

        # 生成损失掩码: 训练的时候指名哪些位置不是我们关心的，哪些位置是我们关心的
        loss_mask = self._generate_loss_mask(input_ids)

        # 构建训练数据 X Y
        X = torch.tensor(input_ids[:-1], dtype=torch.long)
        Y = torch.tensor(input_ids[1:], dtype=torch.long)
        # 对于预训练来说，每个位置都是下一个词的位置，也就是都是我们关心的
        # 但是对于微调来说，比如chat model或者叫问答模型来说，
        # 只有答案所对应的位置是否预测的准，才是我们关心的！！！
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.long) 

        return X, Y, loss_mask
    

class DPODataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=4096):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.bos_id = tokenizer("<|im_start|>assistant", add_special_tokens=False).input_ids
        self.eos_id = tokenizer("<|im_end|>", add_special_tokens=False).input_ids
        
        with open(file_path, 'r', encoding='utf-8') as f:
            self.data = []
            for line in f:
                line = line.strip()
                obj = json.loads(line)
                self.data.append(obj)

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            item = self.data[index]  # 一行数据，其中包含有 chosen 和 rejected
            chosen = item["chosen"]  # yw
            rejected = item["rejected"] # yl
            chosen_prompt = self.tokenizer.apply_chat_template(
                chosen, tokenize=False, add_generation_prompt=False
            )
            rejected_prompt = self.tokenizer.apply_chat_template(
                rejected, tokenize=False, add_generation_prompt=False
            )
            # 下面才是会把文本变成token ids
            chosen_encoding = self.tokenizer(
                chosen_prompt, truncation=True, max_length=self.max_length, padding='max_length'
            )
            rejected_encoding = self.tokenizer(
                rejected_prompt, truncation=True, max_length=self.max_length, padding='max_length'
            )
            chosen_input_ids = chosen_encoding['input_ids']
            chosen_loss_mask = self._generate_loss_mask(chosen_input_ids)

            rejected_input_ids = rejected_encoding['input_ids']
            rejected_loss_mask = self._generate_loss_mask(rejected_input_ids)

            x_chosen = torch.tensor(chosen_input_ids[:-1], dtype=torch.long)
            y_chosen = torch.tensor(chosen_input_ids[1:], dtype=torch.long)
            mask_chosen = torch.tensor(chosen_loss_mask[1:], dtype=torch.long)

            x_rejected = torch.tensor(rejected_input_ids[:-1], dtype=torch.long)
            y_rejected = torch.tensor(rejected_input_ids[1:], dtype=torch.long)
            mask_rejected = torch.tensor(rejected_input_ids[1:], dtype=torch.long)

            return {
                'x_chosen': x_chosen,
                'y_chosen': y_chosen,
                'mask_chosen': mask_chosen,
                'x_rejected': x_rejected,
                'y_rejected': y_rejected,
                'mask_rejected': mask_rejected
            }


    def _generate_loss_mask(self, input_ids):
        # input_ids: question+answer(chosen) 或者 question+answer(rejected)
        loss_mask = [0] * len(input_ids) # 初始化
        i = 0
        while i < len(input_ids):
            # 本质上是字符串匹配，匹配句子中的 <|im_start|>assistant
            if input_ids[i: i+len(self.bos_id)] == self.bos_id:  
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    # 本质上是字符串匹配，匹配句子中的 <|im_end|>
                    if input_ids[end: end+len(self.eos_id)] == self.eos_id:
                        break
                for j in range(start+1, min(end + len(self.eos_id) + 1, self.max_length)):
                    loss_mask[j] = 1  # 就是将 question+answer(rejected) answer 对应mask设置为1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask
        




