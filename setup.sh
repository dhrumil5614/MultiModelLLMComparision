#!/bin/bash
# Setup script for Multi-Model LLM Comparison Framework

set -e  # Exit on error

echo "========================================="
echo "🚀 LLM Comparison Framework Setup"
echo "========================================="
echo ""

# Check Python version
echo "📋 Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "   Python version: $python_version"

# Create virtual environment
echo ""
echo "🔧 Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "   ✅ Virtual environment created"
else
    echo "   ℹ️  Virtual environment already exists"
fi

# Activate virtual environment
echo ""
echo "📦 Activating virtual environment..."
source venv/bin/activate || . venv/Scripts/activate

# Upgrade pip
echo ""
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo ""
echo "📚 Installing dependencies..."
pip install -r requirements.txt

# Create .env file if it doesn't exist
echo ""
echo "🔑 Setting up configuration..."
if [ ! -f "config/.env" ]; then
    cp config/.env.example config/.env
    echo "   ✅ Created config/.env from template"
    echo "   ⚠️  Please edit config/.env and add your API keys!"
else
    echo "   ℹ️  config/.env already exists"
fi

# Create necessary directories
echo ""
echo "📁 Creating directories..."
mkdir -p data/cache
mkdir -p data/results
mkdir -p reports
echo "   ✅ Directories created"

# Make CLI executable
echo ""
echo "🔧 Setting up CLI..."
chmod +x src/cli.py
echo "   ✅ CLI is now executable"

echo ""
echo "========================================="
echo "✅ Setup Complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo "1. Activate the virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "2. Add your API keys to config/.env"
echo ""
echo "3. Test the installation:"
echo "   python src/cli.py list-models"
echo ""
echo "4. Run a quick evaluation:"
echo "   python src/cli.py evaluate --max-prompts 5 --visualize"
echo ""
echo "For more information, see README.md"
echo ""
