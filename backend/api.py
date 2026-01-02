"""
FastAPI Backend for Quotation Agent
Run with: uvicorn api:app --reload --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
import ollama
import json
import re
from datetime import datetime
from pathlib import Path
import os

app = FastAPI(title="Quotation Agent API", version="1.0.0")

# CORS configuration - IMPORTANT for frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response Models
class QuotationRequest(BaseModel):
    message: str
    user_id: Optional[str] = "anonymous"

class LineItem(BaseModel):
    sku: str
    name: str
    quantity: int
    unit_price: float
    line_total: float
    unit_of_measure: str

class Issue(BaseModel):
    type: str
    product: str
    sku: str
    message: str
    requested: Optional[int] = None
    available: Optional[int] = None

class QuotationResponse(BaseModel):
    success: bool
    line_items: List[LineItem]
    subtotal: float
    tax_rate: float
    tax: float
    total: float
    issues: List[Issue]
    timestamp: str
    formatted_text: str

class HealthResponse(BaseModel):
    status: str
    ollama_available: bool
    inventory_loaded: bool
    products_count: int

# Global agent instance
class QuotationAgent:
    def __init__(self, inventory_path: str = "inventory.xlsx"):
        # Resolve path relative to the script's directory or use absolute path
        if not os.path.isabs(inventory_path):
            # Get the directory where api.py is located
            script_dir = Path(__file__).parent
            inventory_path = str(script_dir / inventory_path)
        
        # Check if file exists
        if not os.path.exists(inventory_path):
            raise FileNotFoundError(f"Inventory file not found at: {inventory_path}")
        
        print(f"📖 Loading inventory from: {inventory_path}")
        
        try:
            self.inventory_df = pd.read_excel(inventory_path)
            print(f"✅ Loaded {len(self.inventory_df)} products from inventory")
            
            # Validate required columns
            required_columns = ['name', 'description', 'brand', 'category', 'subcategory', 'tags', 'sku', 'stock', 'price', 'unit_of_measure', 'tax_rate']
            missing_columns = [col for col in required_columns if col not in self.inventory_df.columns]
            if missing_columns:
                raise ValueError(f"Missing required columns in inventory: {missing_columns}. Found columns: {list(self.inventory_df.columns)}")
            
            # Check if dataframe is empty
            if len(self.inventory_df) == 0:
                raise ValueError("Inventory file is empty - no products found")
                
        except Exception as e:
            print(f"❌ Error reading inventory file: {e}")
            raise
        
        self.chroma_client = chromadb.Client()
        self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="paraphrase-multilingual-MiniLM-L12-v2"
        )
        
        try:
            self.chroma_client.delete_collection("inventory")
        except:
            pass
        
        self.collection = self.chroma_client.create_collection(
            name="inventory",
            embedding_function=self.embedding_function
        )
        
        self._index_inventory()
        print("✅ Quotation Agent initialized")
    
    def _index_inventory(self):
        documents = []
        metadatas = []
        ids = []
        
        for idx, row in self.inventory_df.iterrows():
            doc = f"""
            Producto: {row['name']}
            Descripción: {row['description']}
            Marca: {row['brand']}
            Categoría: {row['category']} - {row['subcategory']}
            Tags: {row['tags']}
            SKU: {row['sku']}
            """
            
            documents.append(doc)
            metadatas.append(row.to_dict())
            ids.append(row['sku'])
        
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
    
    def search_products(self, query: str, top_k: int = 3) -> List[Dict]:
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )
        
        products = []
        if results['metadatas']:
            for metadata in results['metadatas'][0]:
                products.append(metadata)
        
        return products
    
    def extract_items_from_message(self, message: str) -> List[Dict]:
        prompt = f"""Eres un asistente que extrae productos y cantidades de mensajes de clientes.

Mensaje del cliente: "{message}"

Tu tarea es identificar:
1. Qué productos está pidiendo
2. Qué cantidad de cada uno

IMPORTANTE: 
- Si el cliente no especifica cantidad, usa 1 como default
- Maneja errores gramaticales y ortográficos comunes
- Sé flexible con sinónimos (ej: "pantalla" = "monitor", "ratón" = "mouse")

Responde SOLO con un JSON array en este formato:
[
  {{"product_description": "descripción del producto", "quantity": número}},
  ...
]

Ejemplo de respuesta:
[
  {{"product_description": "cable hdmi", "quantity": 5}},
  {{"product_description": "adaptador usb-c", "quantity": 10}}
]
"""
        
        try:
            response = ollama.chat(
                model='llama3.2',
                messages=[{'role': 'user', 'content': prompt}],
                options={'temperature': 0.3}
            )
            
            content = response['message']['content']
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            
            if json_match:
                items = json.loads(json_match.group())
                return items
            
            return []
            
        except Exception as e:
            print(f"Error extracting items: {e}")
            return []
    
    def match_products(self, extracted_items: List[Dict]) -> List[Dict]:
        matched_items = []
        
        for item in extracted_items:
            products = self.search_products(item['product_description'], top_k=1)
            
            if products:
                matched_product = products[0]
                matched_product['requested_quantity'] = item['quantity']
                matched_items.append(matched_product)
        
        return matched_items
    
    def validate_and_calculate(self, matched_items: List[Dict]) -> Dict:
        valid_items = []
        issues = []
        
        for item in matched_items:
            sku = item['sku']
            requested_qty = item['requested_quantity']
            available_stock = int(item['stock'])
            
            if available_stock == 0:
                issues.append({
                    'type': 'out_of_stock',
                    'product': item['name'],
                    'sku': sku,
                    'message': f"{item['name']} - Sin stock disponible",
                    'requested': requested_qty,
                    'available': 0
                })
            elif requested_qty > available_stock:
                issues.append({
                    'type': 'insufficient_stock',
                    'product': item['name'],
                    'sku': sku,
                    'requested': requested_qty,
                    'available': available_stock,
                    'message': f"{item['name']} - Solo hay {available_stock} unidades (solicitaste {requested_qty})"
                })
            else:
                valid_items.append(item)
        
        # Calculate totals
        line_items = []
        subtotal = 0
        
        for item in valid_items:
            quantity = item['requested_quantity']
            price = float(item['price'])
            line_total = quantity * price
            subtotal += line_total
            
            line_items.append({
                'sku': item['sku'],
                'name': item['name'],
                'quantity': quantity,
                'unit_price': price,
                'line_total': line_total,
                'unit_of_measure': item['unit_of_measure']
            })
        
        tax_rate = float(valid_items[0]['tax_rate']) if valid_items else 13.0
        tax = subtotal * (tax_rate / 100)
        total = subtotal + tax
        
        return {
            'line_items': line_items,
            'subtotal': subtotal,
            'tax_rate': tax_rate,
            'tax': tax,
            'total': total,
            'issues': issues
        }
    
    def format_quotation_text(self, result: Dict) -> str:
        output = "\n📋 COTIZACIÓN\n"
        output += "="*60 + "\n\n"
        
        if result['line_items']:
            output += "PRODUCTOS:\n"
            output += "-"*60 + "\n"
            
            for item in result['line_items']:
                output += f"{item['quantity']} x {item['name']}\n"
                output += f"  Precio unitario: ${item['unit_price']:.2f}\n"
                output += f"  Subtotal: ${item['line_total']:.2f}\n"
                output += f"  SKU: {item['sku']}\n\n"
            
            output += "-"*60 + "\n"
            output += f"SUBTOTAL:        ${result['subtotal']:.2f}\n"
            output += f"IVA ({result['tax_rate']}%):         ${result['tax']:.2f}\n"
            output += f"TOTAL:           ${result['total']:.2f}\n"
            output += "="*60 + "\n"
        
        if result['issues']:
            output += "\n⚠️ OBSERVACIONES:\n"
            output += "-"*60 + "\n"
            for issue in result['issues']:
                output += f"  • {issue['message']}\n"
        
        return output

# Initialize agent on startup
agent = None

@app.on_event("startup")
async def startup_event():
    global agent
    try:
        # Try to find inventory.xlsx in the current directory or script directory
        inventory_paths = [
            "inventory.xlsx",
            str(Path(__file__).parent / "inventory.xlsx"),
            str(Path.cwd() / "inventory.xlsx"),
        ]
        
        inventory_file = None
        for path in inventory_paths:
            if os.path.exists(path):
                inventory_file = path
                print(f"📁 Found inventory file at: {path}")
                break
        
        if inventory_file is None:
            print(f"❌ ERROR: Could not find inventory.xlsx in any of these locations:")
            for path in inventory_paths:
                print(f"   - {path}")
            print("API will not work until inventory.xlsx is available")
            return
        
        agent = QuotationAgent(inventory_file)
        print("✅ API Ready!")
    except Exception as e:
        print(f"❌ ERROR: Could not initialize agent: {e}")
        print(f"   Exception type: {type(e).__name__}")
        import traceback
        print(f"   Traceback:\n{traceback.format_exc()}")
        print("API will return errors until inventory is loaded")
        agent = None

# API Endpoints
@app.get("/", response_model=dict)
async def root():
    """API information"""
    return {
        "name": "Quotation Agent API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "quotation": "POST /api/quotation",
            "inventory": "/api/inventory"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    ollama_available = False
    try:
        ollama.list()
        ollama_available = True
    except:
        pass
    
    inventory_loaded = agent is not None
    products_count = len(agent.inventory_df) if agent else 0
    
    return {
        "status": "healthy" if (ollama_available and inventory_loaded) else "degraded",
        "ollama_available": ollama_available,
        "inventory_loaded": inventory_loaded,
        "products_count": products_count
    }

@app.post("/api/quotation", response_model=QuotationResponse)
async def create_quotation(request: QuotationRequest):
    """Process a quotation request"""
    
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized. Check inventory.xlsx file.")
    
    try:
        # Extract items
        extracted_items = agent.extract_items_from_message(request.message)
        
        if not extracted_items:
            return QuotationResponse(
                success=False,
                line_items=[],
                subtotal=0.0,
                tax_rate=13.0,
                tax=0.0,
                total=0.0,
                issues=[{
                    'type': 'no_items_found',
                    'product': 'N/A',
                    'sku': 'N/A',
                    'message': 'No pude identificar productos en tu mensaje. Por favor, intenta de nuevo.'
                }],
                timestamp=datetime.now().isoformat(),
                formatted_text="No se pudo procesar la solicitud."
            )
        
        # Match to inventory
        matched_items = agent.match_products(extracted_items)
        
        if not matched_items:
            return QuotationResponse(
                success=False,
                line_items=[],
                subtotal=0.0,
                tax_rate=13.0,
                tax=0.0,
                total=0.0,
                issues=[{
                    'type': 'no_matches',
                    'product': 'N/A',
                    'sku': 'N/A',
                    'message': 'No encontré productos que coincidan en nuestro inventario.'
                }],
                timestamp=datetime.now().isoformat(),
                formatted_text="No se encontraron coincidencias en el inventario."
            )
        
        # Validate and calculate
        result = agent.validate_and_calculate(matched_items)
        
        # Format text
        formatted_text = agent.format_quotation_text(result)
        
        return QuotationResponse(
            success=len(result['line_items']) > 0,
            line_items=result['line_items'],
            subtotal=result['subtotal'],
            tax_rate=result['tax_rate'],
            tax=result['tax'],
            total=result['total'],
            issues=result['issues'],
            timestamp=datetime.now().isoformat(),
            formatted_text=formatted_text
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing quotation: {str(e)}")

@app.get("/api/inventory")
async def get_inventory():
    """Get inventory data"""
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    return agent.inventory_df.to_dict('records')

@app.get("/api/inventory/{sku}")
async def get_product(sku: str):
    """Get specific product by SKU"""
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    product = agent.inventory_df[agent.inventory_df['sku'] == sku]
    
    if product.empty:
        raise HTTPException(status_code=404, detail="Product not found")
    
    return product.to_dict('records')[0]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)