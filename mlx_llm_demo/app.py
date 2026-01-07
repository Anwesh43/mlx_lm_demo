from mlx_lm import load, generate, stream_generate

class LocalModel:
    def __init__(self, model_name):
        model, tokenizer = load(model_name)
        self.model = model 
        self.tokenizer = tokenizer 
        print("TOKENIZER", self.tokenizer)
    
    def generatePrompt(self, prompt : str):
        messages = [
            {
                "role": "user",
                "content": prompt 
            }
        ]
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt = True)
        text = generate(self.model, self.tokenizer, prompt = prompt, verbose = True)
        return text 
    
    def streamPrompt(self, prompt : str):
        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        for resp in stream_generate(self.model, self.tokenizer, prompt = prompt, max_tokens=512):
            print(resp.text, end = "", flush=True)
        

if __name__ == "__main__":
    localModel = LocalModel("mlx-community/Mistral-7B-Instruct-v0.3-4bit")
    #print(localModel.generatePrompt("Write a poem about sky"))
    localModel.streamPrompt("hisotry of football in 200 words")