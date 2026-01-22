from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


llm = ChatGoogleGenerativeAI(
    model = "models/gemini-2.5-flash",
    api_key = "AIzaSyB_vbpXQif-qnaP9HyrRlQONKdLMEeq7Y4",
    temperature = 0.7
)

#raw data
sample_data = [
    {
        "input":"Do you have any vegetarian options?",
        "output":"Absolutely! At Burger Hunt we offer a Veggie Delight burger made with a grilled plant-based patty, fresh lettuce, tomato, and our signature sauce. You can also customize it with extra toppings."
    },
    {
        "input": "My fries were cold when they arrived.",
        "output": "Thanks for letting us know. We want every order to be hot and fresh. We will send you a new batch of fries right away, and we will make sure they are crispy and warm this time."
    },
    {
        "input": "I ordered a cheeseburger but it came without cheese.",
        "output": "We are really sorry about that! At Burger Hunt, cheese is a must on a cheeseburger. We will remake your order right away, and you will also get a voucher for a free side on your next visit."
    },
    {
        "input": "Do you deliver to Gulshan area?",
        "output": "Yes, Burger Hunt delivers to Gulshan! You can place your order through our app or website, and we will get your burgers to you in under 40 minutes."
    },
    {
        "input": "Can I customize my burger with extra patties?",
        "output": "Of course! At Burger Hunt you can add extra patties, cheese, or any toppings you like. Just let us know when placing your order, and we will build it exactly how you want."
    }
    
]

#defining rules for raw data format, NOT rewriting it
transformed_sample_format = PromptTemplate(
    input_variables=["input","output"],
    template = """customer issue : {input}
    Support response : {output}"""
)

#pass both raw data(examples), and rulebook to transform raw data(example_prompt)
fewshot_template = FewShotPromptTemplate(
    prefix = "You are a burger hunt online support assitant. here are some example of response:",
    examples = sample_data,
    example_prompt = transformed_sample_format,
    suffix = """ Return the answer in following format:
    customer issue: {input}
    support response : <your reply here> """,
    input_variables = ["input"]
)

few_shot_formatted = fewshot_template.format(input= "my burger was cold")
#print(few_shot_formatted)
# few_shot_result = llm.invoke (few_shot_formatted)
# print (few_shot_result.content)

oneshot_template = PromptTemplate(
    input_variables=["input"],
    template = """Example Query and response:
Query: When do you close?
Type: Basic question
Answer: we close at 10 pm
Now write a response in this format for {input}"""
)

one_shot_formatted = oneshot_template.format(input="When is the opening hours?")
# print(one_shot_formatted)
# one_shot_result = llm.invoke(one_shot_formatted)
# print(one_shot_result.content)

cot_template = PromptTemplate(
    input_variables = ["input"],
    template = """Given a query think it through step by step:
step 1 : Consider the customer scenario, find specific requiremnts
step 2 : Check avilable menu (menu = burger, pizza, fried rice, soup )
step 3 : from the menu suggest the item that satisfies the most requirements

for this query {input} walk through each step to respond in this format:
Requirements: <one word requirements in comma seperated form>
suggestion : <your suggestion from menu>"""
)
cot_formatted = cot_template.format(input="i'm going on a overnight train tour, iwant something filling for my dinner. what do you recommend?")
#print(cot_formatted)
result_cot = llm.invoke(cot_formatted)
#print (result_cot)
print (result_cot.usage_metadata["total_tokens"])