"""
Translation Report Module
Tracks translation history, generates statistics, and provides export functionality.
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import pandas as pd
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH


class TranslationReporter:
    """Manages translation history and generates reports."""
    
    def __init__(self, storage_path: str = "translation_history.json"):
        """
        Initialize the reporter.
        
        Args:
            storage_path: Path to store translation history
        """
        self.storage_path = storage_path
        self.history = self._load_history()
    
    def _load_history(self) -> List[Dict]:
        """Load translation history from storage."""
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return []
        return []
    
    def _save_history(self):
        """Save translation history to storage."""
        try:
            with open(self.storage_path, 'w', encoding='utf-8') as f:
                json.dump(self.history, f, ensure_ascii=False, indent=2)
        except IOError as e:
            print(f"Error saving history: {e}")
    
    def log_translation(
        self,
        input_text: str,
        output_text: str,
        source_lang: str = "en",
        target_lang: str = "he",
        translation_time: float = 0.0,
        confidence_score: float = 0.0,
        num_sentences: int = 1,
        beam_width: int = 5,
        device: str = "cpu"
    ):
        """
        Log a translation to history.
        
        Args:
            input_text: Source text
            output_text: Translated text
            source_lang: Source language code
            target_lang: Target language code
            translation_time: Time taken for translation (seconds)
            confidence_score: Model confidence score
            num_sentences: Number of sentences translated
            beam_width: Beam search width used
            device: Device used (cpu/cuda)
        """
        entry = {
            "timestamp": datetime.now().isoformat(),
            "input_text": input_text,
            "output_text": output_text,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "translation_time": round(translation_time, 3),
            "confidence_score": round(confidence_score, 3),
            "num_sentences": num_sentences,
            "beam_width": beam_width,
            "device": device,
            "input_length": len(input_text),
            "output_length": len(output_text),
            "word_count": len(input_text.split())
        }
        
        self.history.append(entry)
        self._save_history()
    
    def get_history(self, limit: Optional[int] = None) -> List[Dict]:
        """
        Get translation history.
        
        Args:
            limit: Maximum number of entries to return (None for all)
            
        Returns:
            List of translation entries
        """
        if limit:
            return self.history[-limit:]
        return self.history
    
    def get_statistics(self) -> Dict:
        """
        Generate translation statistics.
        
        Returns:
            Dictionary with various statistics
        """
        if not self.history:
            return {
                "total_translations": 0,
                "total_words_translated": 0,
                "total_sentences_translated": 0,
                "avg_translation_time": 0.0,
                "avg_confidence_score": 0.0,
                "fastest_translation": 0.0,
                "slowest_translation": 0.0,
                "most_recent": None,
                "device_usage": {}
            }
        
        df = pd.DataFrame(self.history)
        
        stats = {
            "total_translations": len(self.history),
            "total_words_translated": int(df['word_count'].sum()),
            "total_sentences_translated": int(df['num_sentences'].sum()),
            "avg_translation_time": float(df['translation_time'].mean()),
            "avg_confidence_score": float(df['confidence_score'].mean()),
            "fastest_translation": float(df['translation_time'].min()),
            "slowest_translation": float(df['translation_time'].max()),
            "most_recent": self.history[-1]['timestamp'],
            "device_usage": df['device'].value_counts().to_dict(),
            "total_characters_translated": int(df['input_length'].sum())
        }
        
        return stats
    
    def get_daily_statistics(self, days: int = 7) -> pd.DataFrame:
        """
        Get translation statistics grouped by day.
        
        Args:
            days: Number of days to include
            
        Returns:
            DataFrame with daily statistics
        """
        if not self.history:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.history)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['date'] = df['timestamp'].dt.date
        
        daily_stats = df.groupby('date').agg({
            'input_text': 'count',
            'word_count': 'sum',
            'translation_time': 'mean',
            'confidence_score': 'mean'
        }).reset_index()
        
        daily_stats.columns = ['date', 'translations', 'words', 'avg_time', 'avg_confidence']
        
        return daily_stats.tail(days)
    
    def export_to_csv(self, filename: str = "translation_report.csv") -> str:
        """
        Export translation history to CSV.
        
        Args:
            filename: Output filename
            
        Returns:
            Path to exported file
        """
        if not self.history:
            return ""
        
        df = pd.DataFrame(self.history)
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        return os.path.abspath(filename)
    
    def export_to_json(self, filename: str = "translation_report.json") -> str:
        """
        Export translation history to JSON.
        
        Args:
            filename: Output filename
            
        Returns:
            Path to exported file
        """
        if not self.history:
            return ""
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)
        
        return os.path.abspath(filename)
    
    def clear_history(self):
        """Clear all translation history."""
        self.history = []
        self._save_history()
    
    def get_top_translations(self, limit: int = 10) -> List[Dict]:
        """
        Get most frequently translated phrases.
        
        Args:
            limit: Maximum number of results
            
        Returns:
            List of top translated phrases with counts
        """
        if not self.history:
            return []
        
        df = pd.DataFrame(self.history)
        top = df['input_text'].value_counts().head(limit)
        
        result = []
        for text, count in top.items():
            # Get the most recent translation for this text
            recent = df[df['input_text'] == text].iloc[-1]
            result.append({
                'input_text': text,
                'output_text': recent['output_text'],
                'count': int(count),
                'last_used': recent['timestamp']
            })
        
        return result
    
    def search_history(self, query: str, limit: int = 50) -> List[Dict]:
        """
        Search translation history by text content.
        
        Args:
            query: Search query
            limit: Maximum results
            
        Returns:
            List of matching translations
        """
        if not self.history:
            return []
        
        query_lower = query.lower()
        results = []
        
        for entry in reversed(self.history):
            if (query_lower in entry['input_text'].lower() or 
                query_lower in entry['output_text'].lower()):
                results.append(entry)
                
                if len(results) >= limit:
                    break
        
        return results
    
    def generate_text_report(
        self,
        input_text: str,
        output_text: str,
        source_lang: str = "English",
        target_lang: str = "Hebrew",
        format_type: str = "txt",
        filename: Optional[str] = None
    ) -> str:
        """
        Generate a simple translated text report.
        
        Args:
            input_text: Source text
            output_text: Translated text
            source_lang: Source language name
            target_lang: Target language name
            format_type: Output format ('txt', 'pdf', 'docx')
            filename: Output filename (auto-generated if None)
            
        Returns:
            Path to generated file
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        if filename is None:
            ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"translation_{ts_file}.{format_type}"
        
        if format_type == "txt":
            return self._generate_txt_report(
                input_text, output_text, source_lang, target_lang, timestamp, filename
            )
        elif format_type == "pdf":
            return self._generate_text_pdf_report(
                input_text, output_text, source_lang, target_lang, timestamp, filename
            )
        elif format_type == "docx":
            return self._generate_text_docx_report(
                input_text, output_text, source_lang, target_lang, timestamp, filename
            )
        else:
            raise ValueError(f"Unsupported format: {format_type}")
    
    def _generate_txt_report(
        self, input_text: str, output_text: str, 
        source_lang: str, target_lang: str, timestamp: str, filename: str
    ) -> str:
        """Generate plain text report."""
        content = f"""Original Text : 
{input_text}

Translated Text: 
{output_text}"""
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return os.path.abspath(filename)
    
    def _generate_text_pdf_report(
        self, input_text: str, output_text: str,
        source_lang: str, target_lang: str, timestamp: str, filename: str
    ) -> str:
        """Generate PDF report for translated text."""
        doc = SimpleDocTemplate(filename, pagesize=letter)
        story = []
        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#667EEA'),
            spaceAfter=30,
            alignment=TA_CENTER
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#764BA2'),
            spaceAfter=12,
            spaceBefore=20
        )
        
        # Hebrew text style (right-to-left)
        hebrew_style = ParagraphStyle(
            'HebrewText',
            parent=styles['BodyText'],
            fontSize=12,
            alignment=TA_RIGHT,
            wordWrap='RTL'
        )
        
        # Title
        story.append(Paragraph("Translation Report", title_style))
        story.append(Spacer(1, 0.2*inch))
        
        # Metadata
        meta_data = [
            ['Generated:', timestamp],
            ['Source Language:', source_lang],
            ['Target Language:', target_lang],
            ['Input Length:', f"{len(input_text)} characters"],
            ['Output Length:', f"{len(output_text)} characters"]
        ]
        
        meta_table = Table(meta_data, colWidths=[2*inch, 4*inch])
        meta_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F7FAFC')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
        ]))
        
        story.append(meta_table)
        story.append(Spacer(1, 0.3*inch))
        
        # Original Text
        story.append(Paragraph(f"Original Text ({source_lang})", heading_style))
        # Escape HTML special characters
        safe_input = input_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\n', '<br/>')
        story.append(Paragraph(safe_input, styles['BodyText']))
        story.append(Spacer(1, 0.3*inch))
        
        # Translated Text (Hebrew - RTL)
        story.append(Paragraph(f"Translated Text ({target_lang})", heading_style))
        # For Hebrew text, escape and preserve
        safe_output = output_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\n', '<br/>')
        
        # Add Hebrew text in a box for better visibility
        hebrew_box = Table([[safe_output]], colWidths=[6*inch])
        hebrew_box.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F7FAFC')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'RIGHT'),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('FONTSIZE', (0, 0), (-1, -1), 12),
            ('TOPPADDING', (0, 0), (-1, -1), 15),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 15),
            ('LEFTPADDING', (0, 0), (-1, -1), 15),
            ('RIGHTPADDING', (0, 0), (-1, -1), 15),
            ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#667EEA'))
        ]))
        story.append(hebrew_box)
        story.append(Spacer(1, 0.5*inch))
        
        # Footer
        footer_style = ParagraphStyle(
            'Footer',
            parent=styles['Normal'],
            fontSize=9,
            textColor=colors.grey,
            alignment=TA_CENTER
        )
        story.append(Paragraph(
            "Generated using a machine-learning translation system.<br/>"
            "For educational and research purposes.",
            footer_style
        ))
        
        doc.build(story)
        return os.path.abspath(filename)
    
    def _generate_text_docx_report(
        self, input_text: str, output_text: str,
        source_lang: str, target_lang: str, timestamp: str, filename: str
    ) -> str:
        """Generate DOCX report for translated text."""
        doc = Document()
        
        # Metadata table
        table = doc.add_table(rows=5, cols=2)
        metadata = [
            ('Generated:', timestamp),
            ('Source Language:', source_lang),
            ('Target Language:', target_lang),
            ('Input Length:', f"{len(input_text)} characters"),
            ('Output Length:', f"{len(output_text)} characters")
        ]
        
        for i, (key, value) in enumerate(metadata):
            table.rows[i].cells[0].text = key
            table.rows[i].cells[1].text = value
        
        doc.add_paragraph() # Spacer
        
        # Original Text
        doc.add_paragraph('Original Text : ')
        doc.add_paragraph(input_text)
        
        # Translated Text
        doc.add_paragraph('Translated Text: ')
        p = doc.add_paragraph(output_text)
        if target_lang == "Hebrew":
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        
        doc.save(filename)
        return os.path.abspath(filename)
    
    def generate_analytics_report(
        self,
        input_text: str,
        output_text: str,
        metrics: Dict,
        model_info: Dict,
        source_lang: str = "English",
        target_lang: str = "Hebrew",
        format_type: str = "pdf",
        filename: Optional[str] = None
    ) -> str:
        """
        Generate detailed analytics report with metrics.
        
        Args:
            input_text: Source text
            output_text: Translated text
            metrics: Dictionary with evaluation metrics
            model_info: Dictionary with model metadata
            source_lang: Source language name
            target_lang: Target language name
            format_type: Output format ('pdf', 'csv', 'json')
            filename: Output filename (auto-generated if None)
            
        Returns:
            Path to generated file
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        if filename is None:
            ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"analytics_report_{ts_file}.{format_type}"
        
        if format_type == "pdf":
            return self._generate_analytics_pdf(
                input_text, output_text, metrics, model_info,
                source_lang, target_lang, timestamp, filename
            )
        elif format_type == "csv":
            return self._generate_analytics_csv(
                input_text, output_text, metrics, model_info,
                source_lang, target_lang, timestamp, filename
            )
        elif format_type == "json":
            return self._generate_analytics_json(
                input_text, output_text, metrics, model_info,
                source_lang, target_lang, timestamp, filename
            )
        else:
            raise ValueError(f"Unsupported format: {format_type}")
    
    def _generate_analytics_pdf(
        self, input_text: str, output_text: str, metrics: Dict, model_info: Dict,
        source_lang: str, target_lang: str, timestamp: str, filename: str
    ) -> str:
        """Generate comprehensive PDF analytics report."""
        doc = SimpleDocTemplate(filename, pagesize=A4,
                               rightMargin=72, leftMargin=72,
                               topMargin=72, bottomMargin=18)
        story = []
        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=26,
            textColor=colors.HexColor('#667EEA'),
            spaceAfter=30,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        )
        
        section_style = ParagraphStyle(
            'SectionHeading',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#764BA2'),
            spaceAfter=12,
            spaceBefore=20,
            fontName='Helvetica-Bold'
        )
        
        subsection_style = ParagraphStyle(
            'SubsectionHeading',
            parent=styles['Heading3'],
            fontSize=12,
            textColor=colors.HexColor('#4A5568'),
            spaceAfter=8,
            spaceBefore=12,
            fontName='Helvetica-Bold'
        )
        
        # Header
        story.append(Paragraph("Translation Analytics Report", title_style))
        story.append(Paragraph(
            "Machine Learning Translation System",
            ParagraphStyle('Subtitle', parent=styles['Normal'],
                          fontSize=12, textColor=colors.grey,
                          alignment=TA_CENTER, spaceAfter=20)
        ))
        story.append(Spacer(1, 0.3*inch))
        
        # Report Metadata
        story.append(Paragraph("1. Report Information", section_style))
        meta_data = [
            ['Report Type:', 'Translation Analytics'],
            ['Generated On:', timestamp],
            ['Report Version:', '1.0'],
        ]
        meta_table = Table(meta_data, colWidths=[2*inch, 4*inch])
        meta_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F7FAFC')),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
        ]))
        story.append(meta_table)
        story.append(Spacer(1, 0.2*inch))
        
        # Translation Summary
        story.append(Paragraph("2. Translation Summary", section_style))
        summary_data = [
            ['Source Language:', source_lang],
            ['Target Language:', target_lang],
            ['Input Length:', f"{len(input_text)} characters ({len(input_text.split())} words)"],
            ['Output Length:', f"{len(output_text)} characters ({len(output_text.split())} words)"],
            ['Sentences Processed:', str(metrics.get('num_sentences', 1))]
        ]
        summary_table = Table(summary_data, colWidths=[2*inch, 4*inch])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F7FAFC')),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 0.2*inch))
        
        # Translated Text
        story.append(Paragraph("3. Translation Output", section_style))
        story.append(Paragraph("Original Text:", subsection_style))
        # Escape HTML characters
        safe_input = input_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\n', '<br/>')
        story.append(Paragraph(safe_input, styles['BodyText']))
        story.append(Spacer(1, 0.15*inch))
        
        story.append(Paragraph("Translated Text (Hebrew):", subsection_style))
        # Hebrew text in a styled box for better visibility
        safe_output = output_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\n', '<br/>')
        
        hebrew_box = Table([[safe_output]], colWidths=[6*inch])
        hebrew_box.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F7FAFC')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'RIGHT'),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('FONTSIZE', (0, 0), (-1, -1), 12),
            ('TOPPADDING', (0, 0), (-1, -1), 15),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 15),
            ('LEFTPADDING', (0, 0), (-1, -1), 15),
            ('RIGHTPADDING', (0, 0), (-1, -1), 15),
            ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#667EEA'))
        ]))
        story.append(hebrew_box)
        story.append(Spacer(1, 0.2*inch))
        
        # Evaluation Metrics
        story.append(Paragraph("4. Evaluation Metrics", section_style))
        metrics_data = [
            ['Metric', 'Value', 'Interpretation'],
            ['Confidence Score', f"{metrics.get('confidence_score', 0):.2%}", 
             'Model certainty (not accuracy)'],
            ['Inference Time', f"{metrics.get('translation_time', 0):.3f}s", 
             'Processing duration'],
            ['Beam Width', str(metrics.get('beam_width', 5)), 
             'Search space breadth'],
        ]
        
        # Add RMSE/MAE if available
        if 'rmse' in metrics:
            metrics_data.append(['RMSE', f"{metrics['rmse']:.4f}", 
                                'Lower = closer to reference'])
        if 'mae' in metrics:
            metrics_data.append(['MAE', f"{metrics['mae']:.4f}", 
                                'Mean absolute error'])
        
        metrics_table = Table(metrics_data, colWidths=[1.5*inch, 1.5*inch, 3*inch])
        metrics_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667EEA')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F7FAFC')])
        ]))
        story.append(metrics_table)
        story.append(Spacer(1, 0.2*inch))
        
        # Interpretation Notes
        story.append(Paragraph("Metric Interpretation Notes:", subsection_style))
        notes = [
            "• <b>Confidence Score:</b> Reflects model certainty, not correctness. High confidence does not guarantee accuracy.",
            "• <b>RMSE:</b> Lower values indicate closer alignment to reference translations (if available).",
            "• <b>Inference Time:</b> Depends on hardware (GPU/CPU), text length, and beam width settings.",
            "• <b>Beam Width:</b> Higher values improve quality but increase processing time."
        ]
        for note in notes:
            story.append(Paragraph(note, styles['BodyText']))
            story.append(Spacer(1, 0.05*inch))
        
        story.append(Spacer(1, 0.2*inch))
        
        # Model Metadata
        story.append(Paragraph("5. Model Metadata", section_style))
        model_data = [
            ['Model Architecture:', model_info.get('architecture', 'MarianMT')],
            ['Model Name:', model_info.get('model_name', 'Helsinki-NLP/opus-mt-en-he')],
            ['Model Version:', model_info.get('version', 'Base')],
            ['Device:', metrics.get('device', 'cpu').upper()],
            ['Fine-tuning Dataset:', model_info.get('dataset', 'Dataset-constrained vocabulary')],
        ]
        model_table = Table(model_data, colWidths=[2*inch, 4*inch])
        model_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F7FAFC')),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
        ]))
        story.append(model_table)
        story.append(Spacer(1, 0.3*inch))
        
        # Constraints & Limitations
        story.append(Paragraph("6. Constraints & Limitations", section_style))
        limitations = [
            "• This model is trained specifically for English → Hebrew translation.",
            "• Vocabulary is constrained to dataset distribution.",
            "• Performance may vary with domain-specific or colloquial text.",
            "• Scores are model-dependent and probabilistic.",
            "• Results should be validated by native speakers for production use."
        ]
        for limitation in limitations:
            story.append(Paragraph(limitation, styles['BodyText']))
            story.append(Spacer(1, 0.05*inch))
        
        story.append(Spacer(1, 0.4*inch))
        
        # Footer
        footer_text = (
            "<i>Generated using a machine-learning translation system.<br/>"
            "Scores are model-dependent and probabilistic.<br/>"
            "For academic, research, and evaluation purposes.</i>"
        )
        footer_style = ParagraphStyle(
            'Footer',
            parent=styles['Normal'],
            fontSize=8,
            textColor=colors.grey,
            alignment=TA_CENTER
        )
        story.append(Paragraph(footer_text, footer_style))
        
        doc.build(story)
        return os.path.abspath(filename)
    
    def _generate_analytics_csv(
        self, input_text: str, output_text: str, metrics: Dict, model_info: Dict,
        source_lang: str, target_lang: str, timestamp: str, filename: str
    ) -> str:
        """Generate CSV analytics report."""
        data = {
            'Timestamp': [timestamp],
            'Source_Language': [source_lang],
            'Target_Language': [target_lang],
            'Input_Text': [input_text],
            'Output_Text': [output_text],
            'Input_Length': [len(input_text)],
            'Output_Length': [len(output_text)],
            'Word_Count': [len(input_text.split())],
            'Confidence_Score': [metrics.get('confidence_score', 0)],
            'Translation_Time': [metrics.get('translation_time', 0)],
            'Beam_Width': [metrics.get('beam_width', 5)],
            'Num_Sentences': [metrics.get('num_sentences', 1)],
            'Device': [metrics.get('device', 'cpu')],
            'Model_Name': [model_info.get('model_name', 'N/A')],
            'Model_Version': [model_info.get('version', 'N/A')],
        }
        
        if 'rmse' in metrics:
            data['RMSE'] = [metrics['rmse']]
        if 'mae' in metrics:
            data['MAE'] = [metrics['mae']]
        
        df = pd.DataFrame(data)
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        return os.path.abspath(filename)
    
    def _generate_analytics_json(
        self, input_text: str, output_text: str, metrics: Dict, model_info: Dict,
        source_lang: str, target_lang: str, timestamp: str, filename: str
    ) -> str:
        """Generate JSON analytics report."""
        report = {
            'report_metadata': {
                'type': 'Translation Analytics',
                'generated_at': timestamp,
                'version': '1.0'
            },
            'translation': {
                'source_language': source_lang,
                'target_language': target_lang,
                'input_text': input_text,
                'output_text': output_text,
                'input_length': len(input_text),
                'output_length': len(output_text),
                'word_count': len(input_text.split())
            },
            'metrics': metrics,
            'model_info': model_info,
            'notes': {
                'confidence_interpretation': 'Reflects model certainty, not correctness',
                'rmse_interpretation': 'Lower values indicate closer alignment to reference',
                'limitations': [
                    'Model-dependent scores',
                    'Probabilistic outputs',
                    'Dataset-constrained vocabulary'
                ]
            }
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        return os.path.abspath(filename)

