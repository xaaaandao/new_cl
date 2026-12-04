import os
import argparse
import logging
import sys
from config import Config
from data import DataManager
from trainer import SupConTrainer
from evaluator import LinearEvaluator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Pipeline de Treinamento SupCon e Avaliação Linear")
    parser.add_argument('--train', action='store_true', help='Executa o treinamento')
    parser.add_argument('--eval', action='store_true', help='Executa a avaliação')
    parser.add_argument('--use_pretrained', action='store_true', default= False, help='Executa a avaliação')
    parser.add_argument('--save_crops', action='store_true', default=False)
    parser.add_argument('--loss_weight', type=float, default=1.0, help='Peso do loss de SupCon')
    parser.add_argument('--dataset_name', type=str, default="pr_dataset", help='Nome do dataset')
    parser.add_argument('--max_iter', type=int, default=-1, help='Número de iterações do SVM')
    parser.add_argument('--f1', nargs=1, choices=["macro", "weighted"], default=["weighted"], help='F1-score weighted ou macro?')
    parser.add_argument('--batch_sizes', type=int, nargs='+', default=[32], help='Lista de batch sizes para executar sequencialmente (preferencialmente múltiplos de 8). Ex: 8 16 32 64 128')
    parser.add_argument('--eval_epochs', type=int, default=-1, help='Número de épocas para avaliar')
    parser.add_argument('--feature_types', nargs='+', default=['backbone'],
                        choices=['backbone', 'genus_head', 'species_head', 'heads_concat', 'all_concat'],
                        help='Features usadas para treinar o SVM (cada uma e avaliada para genero e especie)')
    parser.add_argument('--epochs', type=int, default=2000, help='Número de épocas')
    parser.add_argument('--val_crop', type=float, default=0.1, help='% de informação do crop')
    args = parser.parse_args()

    if not args.train and not args.eval:
        parser.print_help()
        sys.exit(1)
    
    cfg = Config()

    if args.loss_weight < 1:
        cfg.model.loss_weight_genus = args.loss_weight
        cfg.model.loss_weight_species = 1 - args.loss_weight
    cfg.model.use_pretrained = args.use_pretrained
    cfg.train.epochs = args.epochs
    cfg.train.crop_validation_info_ratio = args.val_crop
    cfg.data.dataset_name = args.dataset_name

    if args.batch_sizes is None:
        default_batch = cfg.data.batch_size
        logger.info(f"Flag --batch_sizes não informada. Usando valor padrão do Config: {default_batch}")
        args.batch_sizes = [default_batch]
        
    for b in args.batch_sizes:
        if b <= 0:
            logger.error(f"[ERRO DE CONFIGURAÇÃO] O batch size {b} inválido.")
            logger.error("Todos os batch sizes devem ser inteiros positivos.")
            sys.exit(1)
            
    logger.info(f"Pipeline iniciado para os seguintes batch sizes: {args.batch_sizes}")

    for current_batch_size in args.batch_sizes:
        
        cfg.data.batch_size = current_batch_size
        
        experiment_dir = cfg.get_checkpoint_dir()
        cfg.train.checkpoint_dir = experiment_dir

        logger.info(f"Diretório do Experimento: {experiment_dir}")
    
        cfg.data.batch_size = current_batch_size
        
        logger.info("=" * 60)
        logger.info(f">>> INICIANDO EXECUÇÃO PARA BATCH SIZE: {current_batch_size} <<<")
        logger.info("=" * 60)
        
        if args.train:
            if os.path.exists(experiment_dir):
                logger.error("=" * 60)
                logger.error(f"[ERRO] Modelo já existe!")
                logger.error(f"Pasta encontrada: {experiment_dir}")
                logger.error("Para retreinar, apague a pasta manualmente ou altere os parâmetros.")
                logger.error("=" * 60)
                sys.exit(1)
            else:
                os.makedirs(experiment_dir)
                os.makedirs(os.path.join(experiment_dir, "checkpoints"))
                os.makedirs(os.path.join(experiment_dir, "logs"))
                os.makedirs(os.path.join(experiment_dir, "results"))
                logger.info("Diretorio criado com sucesso.")
        
        if args.eval:
            if not os.path.exists(experiment_dir):
                logger.error(f"[ERRO] Modelo não encontrado para avaliação: {experiment_dir}")
                sys.exit(1)
                
        train_dir_path = os.path.join(cfg.data.data_path, cfg.data.dataset_name, 'treino')
        test_dir_path = os.path.join(cfg.data.data_path, cfg.data.dataset_name, 'teste')

        if not os.path.exists(train_dir_path):
            pass
        
        print(f"Inicializando DataManager e calculando estatísticas em: {train_dir_path}")
        dm = DataManager(cfg.data, train_dir=train_dir_path, train_config=cfg.train, save_crops=args.save_crops)

        if args.train:
            logger.info(">>> INICIANDO TREINAMENTO <<<")
            
            if not os.path.exists(train_dir_path):
                raise FileNotFoundError(f"Dataset de treino não encontrado em {train_dir_path}. Rode o split_dataset.py primeiro.")

            train_loader = dm.get_loader(train_dir_path, is_contrastive=True, mode='train')

            trainer = SupConTrainer(cfg, train_loader, use_pretrained=args.use_pretrained)
            trainer.run()

        if args.eval:
            logger.info(">>> INICIANDO AVALIAÇÃO  <<<")
            
            if not os.path.exists(train_dir_path) or not os.path.exists(test_dir_path):
                raise FileNotFoundError(f"Pastas de treino ou teste não encontradas.")

            train_dir_path2 = os.path.join(cfg.data.data_path, cfg.data.dataset_name, 'treino+eval')
            test_dir_path2 = os.path.join(cfg.data.data_path, cfg.data.dataset_name, 'teste+eval')
            dm2 = DataManager(cfg.data, train_dir=train_dir_path2, train_config=cfg.train, save_crops=args.save_crops)

            logger.info("Carregando loader de Treino para extração de features...")
            eval_train_loader = dm2.get_loader2(train_dir_path2, is_contrastive=False, mode='test')
            
            logger.info("Carregando loader de Teste...")
            eval_test_loader = dm2.get_loader2(test_dir_path2, is_contrastive=False, mode='test')

            evaluator = LinearEvaluator(cfg,
                                        eval_train_loader,
                                        eval_test_loader,
                                        average=args.f1[0],
                                        max_iter=args.max_iter,
                                        eval_epochs = args.eval_epochs,
                                        feature_type=args.feature_types)
            evaluator.run(args.use_pretrained)

if __name__ == '__main__':
    main()