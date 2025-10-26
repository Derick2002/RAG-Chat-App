import requests
from bs4 import BeautifulSoup
import re
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time
import os

def scrape_jac_page_with_requests():
    """
    First attempt using requests and BeautifulSoup
    """
    url = "https://www.jac-lang.org/learn/examples/mtp_examples/fantasy_trading_game/#initialization-and-main-loop"
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Find the main content area
        content_area = soup.find('article') or soup.find('main') or soup.find('div', class_=re.compile(r'content|main|article'))
        
        if not content_area:
            content_area = soup.find('body')
        
        extracted_content = []
        
        # Extract content while preserving structure
        for element in content_area.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'pre', 'code', 'ul', 'ol']):
            if element.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                level = int(element.name[1])
                text = element.get_text().strip()
                if text:
                    extracted_content.append(f"{'#' * level} {text}\n")
            
            elif element.name == 'pre':
                code_text = element.get_text().strip()
                if code_text:
                    # Check if it's inside a code block or has code-like content
                    extracted_content.append(f"```\n{code_text}\n```\n")
            
            elif element.name == 'p':
                text = element.get_text().strip()
                if text:
                    extracted_content.append(f"{text}\n")

            elif element.name in ['ul', 'ol']:
                if not element.find_parent(['ul', 'ol']):  # Avoid nested lists
                    list_items = element.find_all('li', recursive=False)
                    for i, li in enumerate(list_items):
                        text = li.get_text().strip()
                        if text:
                            if element.name == 'ul':
                                extracted_content.append(f"- {text}")
                            else:
                                extracted_content.append(f"{i+1}. {text}")
                    extracted_content.append("")
        
        return '\n'.join(extracted_content)
    
    except Exception as e:
        print(f"Error with requests method: {e}")
        return None

def scrape_jac_page_with_selenium():
    """
    More robust approach using Selenium for JavaScript-heavy pages
    """
    url = "https://www.jac-lang.org/learn/examples/mtp_examples/fantasy_trading_game/#initialization-and-main-loop"
    
    # Configure Chrome options
    chrome_options = Options()
    chrome_options.add_argument("--headless")  # Run in background
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.add_argument("--window-size=1920,1080")
    
    try:
        driver = webdriver.Chrome(options=chrome_options)
        driver.get(url)
        
        # Wait for page to load
        wait = WebDriverWait(driver, 10)
        wait.until(EC.presence_of_element_located((By.TAG_NAME, "body")))
        
        # Additional wait for dynamic content
        time.sleep(3)
        
        # Get page source and parse with BeautifulSoup
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        driver.quit()
        
        # Remove script and style elements
        for element in soup(['script', 'style', 'nav', 'footer', 'header']):
            element.decompose()
        
        extracted_content = []
        
        # Look for main content containers
        main_content = (
            soup.find('main') or 
            soup.find('article') or 
            soup.find('div', class_=re.compile(r'content|main|article|documentation')) or
            soup.find('div', id=re.compile(r'content|main|article'))
        )
        
        if not main_content:
            main_content = soup.find('body')
        
        # Extract structured content
        for element in main_content.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'pre', 'code', 'div', 'section', 'ul', 'ol', 'li']):
            
            # Skip if element is inside a script or style tag
            if element.find_parent(['script', 'style']):
                continue
            
            # Headers
            if element.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                level = int(element.name[1])
                text = element.get_text().strip()
                if text:
                    extracted_content.append(f"\n{'#' * level} {text}\n")
            
            # Code blocks
            elif element.name == 'pre':
                code_text = element.get_text().strip()
                if code_text:
                    # Try to detect language from class names
                    lang = ""
                    if element.get('class'):
                        for cls in element.get('class'):
                            if 'language-' in cls:
                                lang = cls.replace('language-', '')
                                break
                            elif cls in ['python', 'javascript', 'java', 'cpp', 'c', 'html', 'css', 'jac']:
                                lang = cls
                                break
                    
                    extracted_content.append(f"\n```{lang}\n{code_text}\n```\n")
            
            # Inline code
            elif element.name == 'code' and element.parent.name != 'pre':
                code_text = element.get_text().strip()
                if code_text:
                    if '\n' in code_text:  # Multi-line inline code
                        extracted_content.append(f"\n```\n{code_text}\n```\n")
                    else:  # Single line inline code
                        extracted_content.append(f"`{code_text}`")
            
            # Paragraphs
            elif element.name == 'p':
                text = element.get_text().strip()
                if text and not element.find_parent('pre'):
                    extracted_content.append(f"\n{text}\n")
            
            # Lists
            elif element.name in ['ul', 'ol']:
                if not element.find_parent(['ul', 'ol']):  # Avoid nested lists
                    list_items = element.find_all('li', recursive=False)
                    for i, li in enumerate(list_items):
                        text = li.get_text().strip()
                        if text:
                            if element.name == 'ul':
                                extracted_content.append(f"- {text}")
                            else:
                                extracted_content.append(f"{i+1}. {text}")
                    extracted_content.append("")
            
            # Divs with significant text content
            elif element.name == 'div':
                # Only process divs that don't contain other structural elements
                if not element.find(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'pre', 'ul', 'ol']):
                    text = element.get_text().strip()
                    if text and len(text) > 20:  # Only substantial text
                        extracted_content.append(f"\n{text}\n")
        
        return '\n'.join(extracted_content)
    
    except Exception as e:
        print(f"Error with Selenium method: {e}")
        return None

def clean_content(content):
    """
    Clean up the extracted content
    """
    if not content:
        return ""
    
    # Remove excessive whitespace
    content = re.sub(r'\n{3,}', '\n\n', content)
    # content = re.sub(r'[ \t]+', ' ', content)
    
    # Clean up code blocks
    content = re.sub(r'```\n\n+', '```\n', content)
    content = re.sub(r'\n\n+```', '\n```', content)
    
    return content.strip()

def save_content(content, filename="jac_fantasy_game_content"):
    """
    Save content to both .txt and .md files
    """
    # Create output directory if it doesn't exist
    if not os.path.exists('scraped_content'):
        os.makedirs('scraped_content')
    
    # Save as markdown
    md_path = f"scraped_content/{filename}.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("# JAC Language - Fantasy Trading Game Example\n\n")
        f.write(f"*Scraped from: https://www.jac-lang.org/learn/examples/mtp_examples/fantasy_trading_game/#initialization-and-main-loop*\n\n")
        f.write("---\n\n")
        f.write(content)
     
    return md_path

def main():
    print("Starting JAC language page scraping...")
    
    # Try requests first (faster)
    print("Attempting to scrape with requests...")
    content = scrape_jac_page_with_requests()
    
    # If requests fails, try Selenium
    if not content or len(content.strip()) < 100:
        print("Requests method didn't get enough content. Trying Selenium...")
        content = scrape_jac_page_with_selenium()
    
    if content and len(content.strip()) > 50:
        # Clean up content
        content = clean_content(content)
        
        # Save content
        md_path = save_content(content)
        
        print(f"\nScraping completed successfully!")
        print(f"Content saved to:")
        print(f"  - Markdown: {md_path}")
        print("-" * 50)
        
    else:
        print("Failed to extract sufficient content from the page.")
        print("This might be due to:")
        print("- JavaScript-heavy page that needs more sophisticated scraping")
        print("- Anti-bot protection")
        print("- Changes in page structure")
        print("- Network issues")

if __name__ == "__main__":
    main()
