import { spawn } from 'child_process';
import path from 'path';
import { PrismaClient } from '@prisma/client';
import logger from '../utils/logger';

const prisma = new PrismaClient();

export class OCRService {
  private pythonScriptPath: string;

  constructor() {
    this.pythonScriptPath = path.join(
      __dirname,
      '../../../ai-pipeline/src/main.py'
    );
  }

  async extractText(submissionId: string, pdfPath: string): Promise<string> {
    try {
      await prisma.submission.update({
        where: { id: submissionId },
        data: { status: 'PROCESSING_OCR' }
      });

      logger.info(`Starting OCR for submission ${submissionId}`);

      const result = await this.callPythonOCR({
        pdfPath,
        submissionId
      });

      await prisma.submission.update({
        where: { id: submissionId },
        data: {
          extractedText: result.extracted_text,
          status: 'OCR_COMPLETE'
        }
      });

      logger.info(`OCR complete for submission ${submissionId}`);
      return result.extracted_text;
    } catch (error) {
      logger.error(`OCR failed for submission ${submissionId}: ${error}`);
      await prisma.submission.update({
        where: { id: submissionId },
        data: { status: 'ERROR' }
      });
      throw error;
    }
  }

  private async callPythonOCR(payload: any): Promise<any> {
    return new Promise((resolve, reject) => {
      const pythonProcess = spawn('python', [
        this.pythonScriptPath,
        '--mode', 'ocr',
        '--payload', JSON.stringify(payload)
      ]);

      let outputData = '';
      let errorData = '';

      pythonProcess.stdout.on('data', (data) => {
        outputData += data.toString();
      });

      pythonProcess.stderr.on('data', (data) => {
        errorData += data.toString();
        logger.error(`Python OCR stderr: ${data}`);
      });

      pythonProcess.on('close', (code) => {
        if (code !== 0) {
          reject(new Error(`Python OCR process exited with code ${code}: ${errorData}`));
        } else {
          try {
            const result = JSON.parse(outputData);
            resolve(result);
          } catch (parseError) {
            reject(new Error(`Failed to parse Python OCR output: ${parseError}`));
          }
        }
      });
    });
  }
}
