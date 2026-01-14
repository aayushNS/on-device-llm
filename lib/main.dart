import 'dart:async';
import 'dart:developer';
import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:llama_cpp_dart/llama_cpp_dart.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

void main() {
  runApp(const TabletLlmApp());
}

class TabletLlmApp extends StatelessWidget {
  const TabletLlmApp({super.key});

  @override
  Widget build(BuildContext context) {
    final seedColor = Colors.deepPurple;
    return MaterialApp(
      title: 'Tablet LLM',
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(seedColor: seedColor),
      ),
      home: const ChatHomePage(),
    );
  }
}

class ChatHomePage extends StatefulWidget {
  const ChatHomePage({super.key});

  @override
  State<ChatHomePage> createState() => _ChatHomePageState();
}

class _ChatHomePageState extends State<ChatHomePage> {
  final List<String> _lines = [];
  final TextEditingController _promptController = TextEditingController();
  final ScrollController _scrollController = ScrollController();

  LlamaParent? _llama;
  StreamSubscription<String>? _tokenSubscription;
  StreamSubscription<CompletionEvent>? _completionSubscription;

  String? _modelPath;
  String _status = 'Choose a GGUF model to load.';
  bool _loadingModel = false;
  bool _ready = false;

  StringBuffer _currentResponse = StringBuffer();

  @override
  void dispose() {
    _promptController.dispose();
    _scrollController.dispose();
    _tokenSubscription?.cancel();
    _completionSubscription?.cancel();
    _llama?.dispose();
    super.dispose();
  }

  Future<void> _pickModel() async {
    setState(() {
      _status = 'Opening file picker...';
    });

    final result = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['gguf'],
    );
    if (result == null || result.files.isEmpty) {
      setState(() {
        _status = 'Model selection canceled.';
      });
      return;
    }

    final picked = result.files.first;
    final appDoc = await getApplicationDocumentsDirectory();
    final dest = File(p.join(appDoc.path, picked.name));

    setState(() {
      _status = 'Copying ${picked.name} into app storage...';
    });

    try {
      if (picked.path != null) {
        await File(picked.path!).copy(dest.path);
      } else if (picked.bytes != null) {
        await dest.writeAsBytes(picked.bytes!);
      } else {
        throw Exception('Unable to read the selected file.');
      }

      setState(() {
        _modelPath = dest.path;
        _status = 'Model ready: ${p.basename(dest.path)}';
      });
    } catch (e) {
      setState(() {
        _status = 'Failed to copy model: $e';
      });
    }
  }

  Future<void> _loadModel() async {
    if (_modelPath == null || _loadingModel) return;

    setState(() {
      _loadingModel = true;
      _status = 'Loading model...';
    });

    final contextParams = ContextParams()
      ..nCtx = 1024
      ..nPredict = 512
      ..nBatch = 8
      ..nUbatch = 4;

    final samplerParams = SamplerParams()
      ..temp = 0.7
      ..topK = 40
      ..topP = 0.9
      ..penaltyRepeat = 1.1;

    final modelParams = ModelParams()
      ..mainGpu = -1
      ..nGpuLayers = 0
      ..useMemorymap = true
      ..useMemoryLock = false;

    final loadCommand = LlamaLoad(
      path: _modelPath!,
      modelParams: modelParams,
      contextParams: contextParams,
      samplingParams: samplerParams,
      verbose: true,
    );

    final parent = LlamaParent(loadCommand);
    try {
      await parent.init();

      await _tokenSubscription?.cancel();
      await _completionSubscription?.cancel();

      _tokenSubscription = parent.stream.listen((token) {
        _currentResponse.write(token);
        setState(() {});
        _scrollToBottom();
      });

      _completionSubscription = parent.completions.listen((event) {
        if (event.success) {
          _lines.add('Assistant: ${_currentResponse.toString()}');
        } else {
          _lines.add('Assistant error: ${event.errorDetails}');
        }
        _currentResponse.clear();
        setState(() {
          _generating = false;
        });
      });

      _llama?.dispose();
      _llama = parent;

      setState(() {
        _status = 'Model ready. Enter prompt.';
        _ready = true;
      });
    } catch (e, st) {
      await parent.dispose();
      setState(() {
        _status = 'Failed to load: $e';
      });
      log('Load stack: $st');
    } finally {
      setState(() {
        _loadingModel = false;
      });
    }
  }

  bool _generating = false;

  Future<void> _sendPrompt() async {
    final prompt = _promptController.text.trim();
    if (prompt.isEmpty || !_ready || _llama == null || _generating) return;

    setState(() {
      _generating = true;
      _lines.add('You: $prompt');
      _promptController.clear();
      _currentResponse.clear();
    });

    _scrollToBottom();

    try {
      await _llama!.sendPrompt(prompt);
    } catch (e) {
      setState(() {
        _lines.add('Prompt error: $e');
        _generating = false;
      });
    }
  }

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scrollController.hasClients) {
        _scrollController.animateTo(
          _scrollController.position.maxScrollExtent,
          duration: const Duration(milliseconds: 150),
          curve: Curves.easeOut,
        );
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final statusColor = _ready ? Colors.green : Colors.orange;
    return Scaffold(
      appBar: AppBar(title: const Text('Tablet LLM')),
      body: Column(
        children: [
          ListTile(
            title: Text(_status),
            subtitle: Text(_modelPath ?? 'No model selected'),
            leading: Icon(_ready ? Icons.check_circle : Icons.hourglass_top,
                color: statusColor),
            trailing: ElevatedButton(
              onPressed: _pickModel,
              child: const Text('Pick GGUF'),
            ),
          ),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            child: Row(
              children: [
                Expanded(
                  child: ElevatedButton(
                    onPressed: _loadingModel ? null : _loadModel,
                    child: _loadingModel
                        ? const CircularProgressIndicator()
                        : const Text('Load model'),
                  ),
                ),
              ],
            ),
          ),
          const Divider(),
          Expanded(
            child: ListView(
              controller: _scrollController,
              padding: const EdgeInsets.all(16),
              children: [
                for (final line in _lines)
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 4),
                    child: Text(line),
                  ),
                if (_currentResponse.isNotEmpty)
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 4),
                    child: Text('Assistant: ${_currentResponse.toString()}'),
                  ),
              ],
            ),
          ),
          Padding(
            padding: const EdgeInsets.all(16),
            child: Row(
              children: [
                Expanded(
                  child: TextField(
                    controller: _promptController,
                    decoration: const InputDecoration(
                        hintText: 'Enter prompt...',
                        border: OutlineInputBorder()),
                    enabled: _ready && !_generating,
                  ),
                ),
                const SizedBox(width: 12),
                ElevatedButton(
                  onPressed: _ready && !_generating ? _sendPrompt : null,
                  child: const Text('Send'),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
