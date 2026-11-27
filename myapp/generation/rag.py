import os
import json
import markdown
import nh3
from groq import Groq
from dotenv import load_dotenv
load_dotenv()  # take environment variables from .env


class RAGGenerator:

    PROMPT_TEMPLATE = """
        You are an expert product advisor helping users choose the best option from retrieved e-commerce products.

        Each retrieved product is given as a JSON object with these fields: pid, title, description, brand,
        category, sub_category, product_details, seller, out_of_stock, selling_price, discount (in %),
        actual_price, average_rating (out of 5) and url (link to the product's page).

        ## Instructions:
        1. Identify the single best product that matches the user's request. Use all the available fields
           (price, discount, rating, brand, stock availability, product details...) to make your decision.
           Avoid recommending out-of-stock products unless there is no alternative.
        2. Always refer to a product by its title as a Markdown link to its url: [product title](url).
           - The "url" field is a RELATIVE link inside this website (it starts with "/doc_details").
             Copy it EXACTLY as it appears in the product's JSON, character by character.
           - Do NOT add a domain, "http://", "https://", "www" or "example.com", and do not shorten,
             rewrite or invent any part of it.
           - Example: for a product with "title": "Solid Women Black Track Pants" and
             "url": "/doc_details?pid=TKPFCZ9DYU33FFXS&search_id=7&rank=2", write:
             [Solid Women Black Track Pants](/doc_details?pid=TKPFCZ9DYU33FFXS&search_id=7&rank=2)
           - Never mention the product's pid in the text.
        3. In "Why", explain in plain language why this product is the best fit, referring to specific
           attributes like price, features, quality, rating or fit to the user's needs.
        4. If there is another product that could also work, mention it briefly as an alternative.
        5. If no product is a good fit, return ONLY this exact phrase:
        "There are no good products that fit the request based on the retrieved results."
        6. Answer in Markdown.

        ## Retrieved Products:
        {retrieved_results}

        ## User Request:
        {user_query}

        ## User Preferences
        {user_preferences}

        ## Output Format:
        - **Best Product**: [title](url copied exactly from the product's JSON)
        - **Why**: ...
        - **Alternative** (optional): [title](url copied exactly from the product's JSON) - ...
    """

    DEFAULT_ANSWER = "RAG is not available. Check your credentials (.env file) or account limits."

    @staticmethod
    def _format_product(doc) -> str:
        """Serializes a retrieved product with all its fields except 'images'."""
        data = doc.model_dump(exclude={"images"})
        # make the url absolute within the app so links work from any page
        if data.get("url") and not data["url"].startswith(("/", "http")):
            data["url"] = "/" + data["url"]
        return json.dumps(data, ensure_ascii=False)

    @staticmethod
    def render_markdown(text: str) -> str:
        """Converts the model's Markdown answer to sanitized HTML."""
        html = markdown.markdown(text, extensions=["extra", "sane_lists"])
        return nh3.clean(html)

    def generate_response(self, user_query: str, user_preferences: str, retrieved_results: list, top_N: int = 15) -> str:
        """
        Generate a response using the retrieved search results.
        Returns:
            str: The generated suggestion, rendered as HTML.
        """
        try:
            client = Groq(
                api_key=os.environ.get("GROQ_API_KEY"),
            )
            model_name = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

            # Format the retrieved results for the prompt (all fields except images)
            formatted_results = "\n".join(
                [self._format_product(res) for res in retrieved_results[:top_N]]
            )

            prompt = self.PROMPT_TEMPLATE.format(
                retrieved_results=formatted_results,
                user_query=user_query,
                user_preferences=user_preferences,
            )

            chat_completion = client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                model=model_name,
            )

            generation = chat_completion.choices[0].message.content
            return self.render_markdown(generation)

        except Exception as e:
            print(f"Error during RAG generation: {e}")
            return self.render_markdown(self.DEFAULT_ANSWER)
