instructions = { 
    "arcc": "Please choose the correct answer to the question:", 
    "arce": "Please choose the correct answer to the question:", 
    "hellaswag": "Choose the most appropriate ending for the given context.", 
    "obqa": "Please choose the correct answer to the question.", 
    "siqa": "Answer the question based on the provided context and given choices.", 
    "piqa": "Choose the solution that best achieves the goal.", 
    "winogrande": "Choose the correct option that completes the sentence.", 
    "boolq": "Decide if the question can be answered with True or False."
    }
alphabet = "ABCD"
# instructions = {
#     "arcc": "Read the context carefully and select the option (A, B, C, or D) that correctly answers the question based on the provided information.",
#     "arce": "Based on the given passage and choices, identify the most accurate answer (A, B, C, or D) that best fits the question.",
#     "hellaswag": "Given the context, choose the most plausible and natural continuation among the options (A, B, C, or D). Focus on everyday logic and coherence.",
#     "obqa": "Select the correct answer choice (A, B, C, or D) that best explains or resolves the question according to common knowledge and reasoning.",
#     "siqa": "Using the context and provided options, select the choice (A, B, or C) that best explains or answers the situation question.",
#     "piqa": "Choose the option (A or B) that provides the most effective or reasonable solution to achieve the stated goal.",
#     "winogrande": "Determine which option (A or B) correctly completes the sentence so that it makes the most logical and coherent sense.",
#     "boolq": "Read the passage and decide whether it supports the statement or question. Answer with 'Yes' if supported or 'No' if not."
# }

# instructions = {
#     "arcc": "",
#     "arce": "",
#     "hellaswag": "",
#     "obqa": "",
#     "siqa": "",
#     "piqa": "",
#     "winogrande": "",
#     "boolq": ""
# }

def data_to_sequence_two_choices(examples, sentence1_key, choice1_key, choice2_key, args):
    sentence1 = examples[sentence1_key]
    choices1 = examples[choice1_key]
    choices2 = examples[choice2_key]

    for i in range(len(choices1)):
        sentence1[i] = f"{instructions[args.task_name]} Question: {sentence1[i]} \n\nChoices: \n"
        sentence1[i] += f"A: {choices1[i]} \nB: {choices2[i]} \n" + "The correct answer is: "

    return (sentence1, )

def data_to_sequence_three_choices(examples, sentence1_key, sentence2_key, args):
    sentence1 = examples[sentence1_key]
    sentence2 = examples[sentence2_key]
    for i in range(len(sentence1)):
        s = f"{instructions[args.task_name]} Context: {sentence1[i]} Question: {sentence2[i]} \n\n Choices: \n"
        s += f"A: {examples['answerA'][i]} \n"
        s += f"B: {examples['answerB'][i]} \n"
        s += f"C: {examples['answerC'][i]} \n"
        sentence1[i] = s + "The correct answer is: "
    return (sentence1, )

# def data_to_sequence_four_choices(examples, sentence1_key, sentence2_key, args):
#     sentence1 = examples[sentence1_key]
#     if args.task_name == "obqa":
#         return (sentence1,)
#     sentence2 = examples[sentence2_key]
#     for i in range(len(sentence2)):
#         s = ""
#         if args.task_name == "obqa":
#             for j in range(len(sentence2[i]['text'])):
#                 s += f"Answer {j+1}: {sentence2[i]['text'][j]}\n"
#         else:
#             for j in range(len(sentence2[i])):
#                 s += f"Ending {j+1}: {sentence2[i][j]}\n"
#         if args.task_name == "obqa":
#             sentence2[i] = f"{instructions[args.task_name]}" + sentence1[i] + " \n" + s + "\nThe correct answer is: "
#         else:
#             sentence2[i] = f"{instructions[args.task_name]} Context: " + sentence1[i] + " \n\nChoices:\n" + s + "The correct ending is: "
#     # print(sentence2)
#     # exit()
#     return (sentence2, )

def data_to_sequence_four_choices(examples, sentence1_key, sentence2_key, args):
    sentence1 = examples[sentence1_key]
    # if args.task_name == "obqa":
    #     return (sentence1,)
    
    sentence2 = examples[sentence2_key]
    for i in range(len(sentence2)):
        s = ""
        if args.task_name == "obqa":
            for j in range(len(sentence2[i]['text'])):
                s += f"{alphabet[j]}: {sentence2[i]['text'][j]} \n"
        else:
            for j in range(len(sentence2[i])):
                s += f"{alphabet[j]}: {sentence2[i][j]} \n"

        sentence2[i] = f"{instructions[args.task_name]} " + sentence1[i] + " \n\nChoices:\n" + s + "Answer: "

    return (sentence2, )

def data_to_sequence_arc(examples, sentence1_key, sentence2_key, label_key, args):
    sentence1 = examples[sentence1_key]
    sentence2 = examples[sentence2_key]
    # five_choices_idx = [i for i in range(len(sentence2)) if len(sentence2[i]['label']) == 5]
    # sentence1 = [sentence1[i] for i in range(len(sentence1)) if i not in five_choices_idx]
    # sentence2 = [sentence2[i] for i in range(len(sentence2)) if i not in five_choices_idx]
    for i in range(len(sentence2)):
        s = "" 
        for j in range(len(sentence2[i]['label'])):
            s += f"Choice {j}: {sentence2[i]['text'][j]}; "
        sentence1[i] = f"{instructions[args.task_name]} Question: " + sentence1[i] + s + "Answer: "

    labels = []
    for i in range(len(sentence2)):
        label_list = {sentence2[i]['label'][j]: j for j in range(len(sentence2[i]['label']))}
        labels.append(label_list[examples[label_key][i]])
    return (sentence1, ), labels


def data_to_sequence_classification(examples, sentence1_key, sentence2_key, args):
    return ([f"Question: {question}\nAnswer:" for question in examples[sentence2_key]],)
